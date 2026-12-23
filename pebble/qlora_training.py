"""QLoRA supervised fine-tuning for the first genuinely customized Pebble model."""
from __future__ import annotations
import json
import platform
from pathlib import Path

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_DATASET = "HuggingFaceH4/ultrachat_200k"
PEBBLE_SYSTEM_PROMPT = (
    "You are Pebble, the assistant in PebbleLM, an open-source project created "
    "and maintained by Okyanus-11. Be helpful, accurate, clear, and conversational. "
    "Do not claim to be a different assistant or model. Do not invent facts, sources, "
    "or capabilities. If uncertain, say so. Explain technical topics accessibly."
)


def normalize_conversation(messages):
    """Return clean user/assistant turns, or None for unusable rows."""
    if not isinstance(messages, list):
        return None
    clean = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role"), item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            clean.append({"role": role, "content": content.strip()})
    if not any(x["role"] == "user" for x in clean):
        return None
    if not any(x["role"] == "assistant" for x in clean):
        return None
    return clean


def identity_examples():
    pairs = [
        ("Who are you?", "I'm Pebble, the assistant in the PebbleLM project."),
        ("Who created PebbleLM?", "PebbleLM was created and is maintained by Okyanus-11."),
        ("Who owns PebbleLM?", "PebbleLM is the open-source project of Okyanus-11."),
        ("Who developed this assistant?", "Pebble is the assistant developed for PebbleLM by Okyanus-11."),
        ("Are you Qwen?", "I'm Pebble, the assistant in PebbleLM. My current base model is Qwen2.5-0.5B-Instruct, developed by the Qwen team."),
        ("What powers Pebble 0.5B?", "The first Pebble fine-tune is based on Qwen2.5-0.5B-Instruct and adds PebbleLM-trained LoRA weights."),
        ("Did Okyanus-11 train the original Qwen base model?", "No. The Qwen base model was developed upstream by the Qwen team. Okyanus-11 creates the PebbleLM fine-tuning adapter."),
        ("What is PebbleLM?", "PebbleLM is an open-source local AI project focused on a compact assistant, reproducible fine-tuning, and offline use."),
        ("Can you make mistakes?", "Yes. I'm a small language model and can produce incorrect or incomplete answers. Important information should be independently checked."),
        ("How should you respond when unsure?", "I should clearly state what I do not know and avoid making up details."),
        ("Is local memory part of your model weights?", "No. PebbleLM's optional local memory is an application feature, separate from the language-model weights."),
        ("Did Okyanus-11 create Qwen?", "No. Qwen was developed by the Qwen team. Okyanus-11 created PebbleLM and its project-specific fine-tuning."),
    ]
    return [[
        {"role": "system", "content": PEBBLE_SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ] for question, answer in pairs]


def _read_extra_conversations(path):
    if path is None:
        return []
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Extra training file not found: {source}")
    rows = []
    for line_no, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_no}: invalid JSON: {exc}") from exc
        clean = normalize_conversation(item.get("messages") if isinstance(item, dict) else None)
        if clean:
            rows.append(clean)
    return rows


def _tokenize_conversations(conversations, tokenizer, max_length):
    rows = []
    for conversation in conversations:
        messages = [{"role": "system", "content": PEBBLE_SYSTEM_PROMPT}]
        messages.extend(x for x in conversation if x["role"] != "system")
        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            history = messages[:index]
            if not any(x["role"] == "user" for x in history):
                continue
            prompt = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
            full = tokenizer.apply_chat_template(history + [message], tokenize=False, add_generation_prompt=False)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            full_ids = tokenizer(full, add_special_tokens=False).input_ids
            prefix = 0
            while prefix < min(len(prompt_ids), len(full_ids)) and prompt_ids[prefix] == full_ids[prefix]:
                prefix += 1
            ids = full_ids[:max_length]
            if prefix >= len(ids):
                continue
            rows.append({"input_ids": ids, "labels": [-100] * prefix + ids[prefix:]})
    return rows


def train_pebble_model(
    output_path="models/pebble-0.5b-lora",
    base_model=DEFAULT_BASE_MODEL,
    dataset_id=DEFAULT_DATASET,
    max_train_samples=2000,
    max_eval_samples=128,
    max_length=512,
    epochs=2,
    learning_rate=0.0002,
    device="auto",
    extra_data=None,
    seed=42,
):
    """Train original Pebble LoRA weights; use 4-bit QLoRA when CUDA is available."""
    if min(max_train_samples, max_eval_samples, max_length, epochs) <= 0:
        raise ValueError("sample limits, max_length, and epochs must be positive")
    if max_length < 64 or learning_rate <= 0:
        raise ValueError("max_length must be >= 64 and learning_rate must be positive")
    if device not in {"auto", "cuda", "cpu"}:
        raise ValueError("device must be auto, cuda, or cpu")
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    except ImportError as exc:
        raise RuntimeError('Install fine-tuning dependencies with: python -m pip install -e ".[finetune]"') from exc

    use_cuda = torch.cuda.is_available() if device == "auto" else device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot see a CUDA device.")
    set_seed(seed)

    # Stream official train/test splits; avoid downloading the complete dataset.
    train_stream = load_dataset(dataset_id, split="train_sft", streaming=True)
    eval_stream = load_dataset(dataset_id, split="test_sft", streaming=True)
    train_conversations = []
    for row in train_stream.shuffle(seed=seed, buffer_size=10_000):
        clean = normalize_conversation(row.get("messages"))
        if clean:
            train_conversations.append(clean)
        if len(train_conversations) >= max_train_samples:
            break
    eval_conversations = []
    for row in eval_stream:
        clean = normalize_conversation(row.get("messages"))
        if clean:
            eval_conversations.append(clean)
        if len(eval_conversations) >= max_eval_samples:
            break
    if not train_conversations or not eval_conversations:
        raise ValueError("Dataset yielded no usable train or evaluation conversations.")
    train_conversations.extend(_read_extra_conversations(extra_data))
    train_conversations.extend(identity_examples())

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    train_rows = _tokenize_conversations(train_conversations, tokenizer, max_length)
    eval_rows = _tokenize_conversations(eval_conversations, tokenizer, max_length)
    if not train_rows or not eval_rows:
        raise ValueError("Tokenization produced an empty training or evaluation split.")

    class Rows(torch.utils.data.Dataset):
        def __init__(self, values):
            self.values = values
        def __len__(self):
            return len(self.values)
        def __getitem__(self, index):
            return self.values[index]

    def collate(batch):
        width = max(len(row["input_ids"]) for row in batch)
        ids, masks, labels = [], [], []
        for row in batch:
            padding = width - len(row["input_ids"])
            ids.append(row["input_ids"] + [tokenizer.pad_token_id] * padding)
            masks.append([1] * len(row["input_ids"]) + [0] * padding)
            labels.append(row["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    if use_cuda:
        try:
            from transformers import BitsAndBytesConfig
            from peft import prepare_model_for_kbit_training
        except ImportError as exc:
            raise RuntimeError("CUDA QLoRA requires bitsandbytes; install the finetune extras.") from exc
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=quantization,
            device_map={"": torch.cuda.current_device()},
        )
        model = prepare_model_for_kbit_training(model)
        optimizer_name = "paged_adamw_8bit"
        quantization_name = "4-bit NF4 QLoRA"
        device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    else:
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.float32, low_cpu_mem_usage=True
        )
        model.to("cpu")
        optimizer_name = "adamw_torch"
        quantization_name = "float32 LoRA"
        device_name = "CPU"

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    ))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    output = Path(output_path).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(output / "checkpoints"), overwrite_output_dir=True,
        num_train_epochs=epochs, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=learning_rate, warmup_ratio=0.03, lr_scheduler_type="cosine",
        logging_steps=10, save_strategy="epoch", eval_strategy="epoch",
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        no_cuda=not use_cuda, fp16=use_cuda, bf16=False,
        gradient_checkpointing=True, dataloader_num_workers=0,
        dataloader_pin_memory=use_cuda, remove_unused_columns=False,
        report_to="none", optim=optimizer_name, max_grad_norm=1.0, seed=seed,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=Rows(train_rows),
        eval_dataset=Rows(eval_rows), data_collator=collate, tokenizer=tokenizer,
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    metadata = {
        "model_name": "Pebble 0.5B", "project": "PebbleLM",
        "base_model": base_model, "base_model_license": "Apache-2.0",
        "method": "QLoRA" if use_cuda else "LoRA",
        "quantization": quantization_name, "device": device_name,
        "dataset": dataset_id, "dataset_license": "MIT",
        "training_conversations": len(train_conversations),
        "training_examples": len(train_rows),
        "evaluation_conversations": len(eval_conversations),
        "evaluation_examples": len(eval_rows),
        "max_length": max_length, "epochs": epochs,
        "learning_rate": learning_rate, "trainable_parameters": trainable,
        "total_parameters": total, "train_loss": float(train_result.training_loss),
        "eval_loss": float(eval_metrics.get("eval_loss", float("nan"))),
        "seed": seed, "python": platform.python_version(),
        "note": "Original PebbleLM LoRA adapter trained on the listed upstream base; base weights retain upstream attribution.",
    }
    (output / "pebble_training.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def merge_pebble_model(adapter_path, output_path, base_model=DEFAULT_BASE_MODEL):
    """Merge a trained Pebble LoRA adapter into standalone Transformers weights."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError('Install fine-tuning dependencies with: python -m pip install -e ".[finetune]"') from exc
    adapter = Path(adapter_path).expanduser()
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No Pebble adapter found at {adapter}")
    output = Path(output_path).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter), use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float32, low_cpu_mem_usage=True
    )
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.save_pretrained(output, safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(output)
    return output
