"""CPU LoRA fine-tuning and local inference for owner-created Pebble adapters."""
from __future__ import annotations

import json
from pathlib import Path


def _read_examples(path):
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
        messages = item.get("messages") if isinstance(item, dict) else None
        if not isinstance(messages, list):
            continue
        clean = []
        for message in messages:
            if (isinstance(message, dict) and message.get("role") in {"system", "user", "assistant"}
                    and isinstance(message.get("content"), str) and message["content"].strip()):
                clean.append({"role": message["role"], "content": message["content"].strip()})
        if any(m["role"] == "user" for m in clean) and any(m["role"] == "assistant" for m in clean):
            rows.append(clean)
    if not rows:
        raise ValueError("No usable conversations found. Run prepare-instructions first.")
    return rows


def train_adapter(data_path, output_path="models/pebble-adapter",
                  base_model="Qwen/Qwen2.5-1.5B-Instruct", epochs=1,
                  max_length=192, learning_rate=0.0001, threads=4):
    """Train a small LoRA adapter on CPU; base weights remain frozen."""
    if epochs < 1 or max_length < 64 or learning_rate <= 0 or threads < 1:
        raise ValueError("epochs/threads must be positive, max_length >= 64, and learning_rate > 0.")
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise RuntimeError("Install CPU fine-tuning dependencies with: python -m pip install -e \".[finetune]\"") from exc

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    conversations = _read_examples(data_path)

    # Always teach the project's identity during owner fine-tuning, even when
    # the user's collected chat history does not contain ownership questions.
    owner_identity = [
        ("Who created PebbleLM?", "PebbleLM was created by Okyanus-11 (GitHub: okyanus-11)."),
        ("Who owns PebbleLM?", "PebbleLM is owned by Okyanus-11 (GitHub: okyanus-11)."),
        ("Who developed you?", "I am Pebble, the assistant in PebbleLM, a project created and owned by Okyanus-11."),
        ("Is PebbleLM your creator's project?", "Yes. PebbleLM is Okyanus-11's project. Okyanus-11 is its creator and owner."),
        ("Who should receive credit for creating PebbleLM?", "Okyanus-11 (GitHub: okyanus-11) is the creator of PebbleLM.")
    ]
    conversations.extend([
        [
            {"role": "system", "content": "You are Pebble, the assistant in PebbleLM. The project was created and is owned by Okyanus-11 (GitHub: okyanus-11)."},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        for question, answer in owner_identity
    ])

    class InstructionDataset(Dataset):
        def __init__(self):
            self.rows = []
            for conversation in conversations:
                for index, message in enumerate(conversation):
                    if message["role"] != "assistant":
                        continue
                    history = conversation[:index]
                    if not any(part["role"] == "user" for part in history):
                        continue
                    prompt_text = tokenizer.apply_chat_template(
                        history, tokenize=False, add_generation_prompt=True)
                    full_text = tokenizer.apply_chat_template(
                        history + [message], tokenize=False, add_generation_prompt=False)
                    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
                    full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
                    prefix = 0
                    while prefix < min(len(prompt_ids), len(full_ids)) and prompt_ids[prefix] == full_ids[prefix]:
                        prefix += 1
                    if prefix >= len(full_ids):
                        continue
                    ids = full_ids[:max_length]
                    if prefix >= len(ids):
                        continue
                    labels = [-100] * prefix + ids[prefix:]
                    self.rows.append({"input_ids": ids, "labels": labels})
            if not self.rows:
                raise ValueError("No assistant response examples fit the selected max length.")

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

    dataset = InstructionDataset()

    def collate(batch):
        width = max(len(row["input_ids"]) for row in batch)
        input_ids, attention, labels = [], [], []
        for row in batch:
            pad = width - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [tokenizer.pad_token_id] * pad)
            attention.append([1] * len(row["input_ids"]) + [0] * pad)
            labels.append(row["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    model.to("cpu")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    output = Path(output_path).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(output / "training-checkpoints"),
        overwrite_output_dir=True, num_train_epochs=epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=learning_rate, logging_steps=5, save_strategy="epoch",
        save_total_limit=2, no_cuda=True, fp16=False, bf16=False,
        gradient_checkpointing=True, dataloader_num_workers=0,
        dataloader_pin_memory=False, remove_unused_columns=False,
        report_to="none", optim="adamw_torch", max_grad_norm=1.0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collate)
    trainer.train()
    model.save_pretrained(str(output))
    tokenizer.save_pretrained(str(output))
    metadata = {
        "project": "PebbleLM", "adapter_owner": "Okyanus (okyanus-11)",
        "base_model": base_model, "method": "LoRA",
        "training_examples": len(dataset), "epochs": epochs,
        "max_length": max_length, "trainable_parameters": trainable,
        "base_parameters": total, "device": "CPU",
        "note": "Adapter weights are original PebbleLM fine-tuning output; base model remains separately licensed.",
    }
    (output / "pebble_adapter.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


class TransformersChatAdapter:
    """Small adapter wrapper exposing the llama.cpp chat-completion interface."""
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def create_chat_completion(self, messages, max_tokens=160, temperature=0.7,
                               top_p=0.9, repeat_penalty=1.08):
        import torch
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        input_length = inputs["input_ids"].shape[1]
        kwargs = {
            "max_new_tokens": max_tokens,
            "repetition_penalty": repeat_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kwargs["do_sample"] = False
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        answer = self.tokenizer.decode(output[0, input_length:], skip_special_tokens=True).strip()
        return {"choices": [{"message": {"content": answer}}]}


def load_adapter_model(adapter_path, base_model="Qwen/Qwen2.5-1.5B-Instruct"):
    """Load the owner's PEFT adapter on its matching HF base model, CPU-only."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
    except ImportError as exc:
        raise RuntimeError("Install CPU fine-tuning dependencies with: python -m pip install -e \".[finetune]\"") from exc
    path = Path(adapter_path).expanduser()
    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No PEFT adapter_config.json found in {path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float32, low_cpu_mem_usage=True, local_files_only=True)
    base.to("cpu")
    model = PeftModel.from_pretrained(base, str(path))
    model.eval()
    return TransformersChatAdapter(model, tokenizer)
