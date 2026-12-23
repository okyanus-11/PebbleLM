import argparse
import json
import platform
import sys
from pathlib import Path
import numpy as np
from . import __version__
from .bigram import BigramLanguageModel
from .benchmark import benchmark_generation
from .base_benchmark import benchmark_local_model
from .instruction_data import prepare_instruction_data
from .adapter_training import train_adapter, load_adapter_model
from .qlora_training import DEFAULT_BASE_MODEL, train_pebble_model, merge_pebble_model
from .chat import run_chat
from .config import ModelConfig
from .corpus import load_corpus
from .evaluation import evaluate_model
from .generation import generate
from .model import TinyTransformer
from .quantization import QuantizedTransformer, quantize_checkpoint
from .neural import NeuralBigram, train_neural_bigram
from .transformer_training import train_transformer_head, train_transformer
from .tokenizer import ByteTokenizer
from .training import train_file
from .local_runtime import DEFAULT_MODEL_PATH, download_base_model, load_local_model, run_pretrained_chat


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pebble", description="Tiny local language model tools")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info")
    download_base = sub.add_parser("download-base", help="Download Pebble 1.0 for offline chat")
    download_base.add_argument("--output", default=DEFAULT_MODEL_PATH)
    chat_base = sub.add_parser("chat-base", help="Chat with Pebble 1.0 offline")
    chat_base.add_argument("--model", default=DEFAULT_MODEL_PATH)
    chat_base.add_argument("--context", type=int, default=4096, help="Context window in tokens (default: 4096)")
    chat_base.add_argument("--threads", type=int)
    chat_base.add_argument("--max-new-tokens", type=int, default=160)
    chat_base.add_argument("--temperature", type=float, default=0.7)
    chat_base.add_argument("--knowledge-db", default="data/pebble-knowledge.sqlite3")
    identity_check = sub.add_parser("check-identity", help="Ask Pebble what model it is and check for unwanted model-name leakage")
    identity_check.add_argument("--model", default=DEFAULT_MODEL_PATH)
    identity_check.add_argument("--context", type=int, default=4096)
    identity_check.add_argument("--threads", type=int)
    base_bench = sub.add_parser("benchmark-base", help="Benchmark Pebble 1.0 speed and process memory")
    base_bench.add_argument("--model", default=DEFAULT_MODEL_PATH)
    base_bench.add_argument("--prompt", default="Explain what a CPU does.")
    base_bench.add_argument("--tokens", type=int, default=64)
    base_bench.add_argument("--warmup", type=int, default=8)
    base_bench.add_argument("--context", type=int, default=4096)
    base_bench.add_argument("--threads", type=int)
    prep_instructions = sub.add_parser("prepare-instructions", help="Prepare deduplicated JSONL instruction data")
    prep_instructions.add_argument("--input", required=True)
    prep_instructions.add_argument("--output", default="data/instructions.jsonl")
    train_lora = sub.add_parser("train-adapter", help="Train your own CPU LoRA adapter on local instruction data")
    train_lora.add_argument("--data", default="data/instructions.jsonl")
    train_lora.add_argument("--output", default="models/pebble-adapter")
    train_lora.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    train_lora.add_argument("--epochs", type=int, default=1)
    train_lora.add_argument("--max-length", type=int, default=192)
    train_lora.add_argument("--learning-rate", type=float, default=0.0001)
    train_lora.add_argument("--threads", type=int, default=4)
    chat_adapter = sub.add_parser("chat-adapter", help="Chat with your locally trained Pebble LoRA adapter")
    chat_adapter.add_argument("--adapter", default="models/pebble-adapter")
    chat_adapter.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    chat_adapter.add_argument("--max-new-tokens", type=int, default=160)
    chat_adapter.add_argument("--temperature", type=float, default=0.7)
    chat_adapter.add_argument("--knowledge-db", default="data/pebble-knowledge.sqlite3")
    train_pebble = sub.add_parser("train-pebble", help="Fine-tune the first Pebble model with QLoRA on CUDA or LoRA on CPU")
    train_pebble.add_argument("--output", default="models/pebble-0.5b-lora")
    train_pebble.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    train_pebble.add_argument("--dataset", default="HuggingFaceH4/ultrachat_200k")
    train_pebble.add_argument("--max-train-samples", type=int, default=2000)
    train_pebble.add_argument("--max-eval-samples", type=int, default=128)
    train_pebble.add_argument("--max-length", type=int, default=512)
    train_pebble.add_argument("--epochs", type=int, default=2)
    train_pebble.add_argument("--learning-rate", type=float, default=0.0002)
    train_pebble.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    train_pebble.add_argument("--extra-data", help="Optional owner-curated JSONL conversations")
    train_pebble.add_argument("--seed", type=int, default=42)
    merge_pebble = sub.add_parser("merge-pebble", help="Merge a trained Pebble adapter into its base model")
    merge_pebble.add_argument("--adapter", default="models/pebble-0.5b-lora")
    merge_pebble.add_argument("--output", default="models/pebble-0.5b-merged")
    merge_pebble.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    init = sub.add_parser("init")
    init.add_argument("--output", default="models/pebble-tiny.npz")
    train = sub.add_parser("train", help="Train the compact statistical bigram baseline")
    train.add_argument("--data", required=True, help="UTF-8 text corpus")
    train.add_argument("--output", default="models/pebble-bigram.npz")
    train.add_argument("--smoothing", type=float, default=0.1)
    neural = sub.add_parser("train-neural", help="Train a tiny neural next-byte model with Adam")
    neural.add_argument("--data", required=True)
    neural.add_argument("--output", default="models/pebble-neural.npz")
    neural.add_argument("--steps", type=int, default=1000, help="Additional Adam steps to run")
    neural.add_argument("--batch-size", type=int, default=64)
    neural.add_argument("--embedding-dim", type=int, default=32)
    neural.add_argument("--learning-rate", type=float, default=0.01)
    neural.add_argument("--seed", type=int, default=42)
    neural.add_argument("--resume", action="store_true", help="Continue from an existing neural checkpoint and Adam state")
    th = sub.add_parser("train-transformer-head", help="Train the Transformer vocabulary head (backbone frozen)")
    th.add_argument("--data", required=True)
    th.add_argument("--output", default="models/pebble-transformer.npz")
    th.add_argument("--steps", type=int, default=100)
    th.add_argument("--batch-size", type=int, default=2)
    th.add_argument("--sequence-length", type=int, default=32)
    th.add_argument("--learning-rate", type=float, default=0.001)
    th.add_argument("--seed", type=int, default=42)
    th.add_argument("--resume", action="store_true")
    full = sub.add_parser("train-transformer", help="Train all Transformer layers with NumPy backpropagation")
    full.add_argument("--data", required=True)
    full.add_argument("--output", default="models/pebble-transformer-full.npz")
    full.add_argument("--steps", type=int, default=100)
    full.add_argument("--batch-size", type=int, default=1)
    full.add_argument("--sequence-length", type=int, default=32)
    full.add_argument("--d-model", type=int, default=64)
    full.add_argument("--n-heads", type=int, default=4)
    full.add_argument("--n-layers", type=int, default=2)
    full.add_argument("--d-ff", type=int, default=128)
    full.add_argument("--max-seq-len", type=int)
    full.add_argument("--learning-rate", type=float, default=0.0003)
    full.add_argument("--grad-clip", type=float, default=1.0)
    full.add_argument("--seed", type=int, default=42)
    full.add_argument("--resume", action="store_true")
    full.add_argument("--checkpoint-every", type=int, default=100,
                      help="Save a resumable checkpoint every N steps (0 disables periodic saves)")
    full.add_argument("--log-every", type=int, default=100,
                      help="Print training progress every N steps")
    prep = sub.add_parser("prepare-corpus", help="Combine a text file or folder into a clean UTF-8 corpus")
    prep.add_argument("--input", required=True)
    prep.add_argument("--output", default="data/combined-corpus.txt")
    quant = sub.add_parser("quantize", help="Convert float32 Transformer weights to INT8")
    quant.add_argument("--model", required=True)
    quant.add_argument("--output", default="models/pebble-transformer-int8.npz")
    evaluate = sub.add_parser("evaluate", help="Measure a Transformer checkpoint on a UTF-8 evaluation corpus")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--sequence-length", type=int)
    bench = sub.add_parser("benchmark", help="Measure local Transformer generation speed and process memory")
    bench.add_argument("--model", required=True)
    bench.add_argument("--prompt", default="Hello")
    bench.add_argument("--tokens", type=int, default=64)
    bench.add_argument("--warmup", type=int, default=2)
    bench.add_argument("--seed", type=int, default=123)
    chat = sub.add_parser("chat", help="Start a local multi-turn Transformer chat")
    chat.add_argument("--model", required=True)
    chat.add_argument("--max-new-tokens", type=int, default=120)
    chat.add_argument("--temperature", type=float, default=0.8)
    chat.add_argument("--top-k", type=int, default=40)
    chat.add_argument("--top-p", type=float, default=0.95)
    chat.add_argument("--repetition-penalty", type=float, default=1.1)
    chat.add_argument("--seed", type=int)
    gen = sub.add_parser("generate")
    gen.add_argument("--model", required=True)
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--max-new-tokens", type=int, default=40)
    gen.add_argument("--temperature", type=float, default=0.8)
    gen.add_argument("--top-k", type=int, default=40)
    gen.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling threshold (0, 1]")
    gen.add_argument("--repetition-penalty", type=float, default=1.0, help="Penalize previously generated byte tokens")
    gen.add_argument("--seed", type=int)
    args = parser.parse_args(argv)

    if args.command == "download-base":
        try:
            path = download_base_model(args.output)
        except Exception as exc:
            parser.error(str(exc))
        print(f"Pebble 1.0 ready: {path} ({path.stat().st_size / 1_000_000:.1f} MB)")
        print("The bundled weights are externally pretrained; see THIRD_PARTY_NOTICES.md for provenance and license details.")
    elif args.command == "chat-base":
        try:
            model = load_local_model(args.model, args.context, args.threads)
            run_pretrained_chat(model, args.max_new_tokens, args.temperature, knowledge_path=args.knowledge_db)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    elif args.command == "check-identity":
        try:
            model = load_local_model(args.model, args.context, args.threads)
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are Pebble, the assistant inside PebbleLM. "
                        "PebbleLM was created and is owned by Okyanus-11 (GitHub: okyanus-11). "
                        "When asked what model you are, identify yourself as Pebble. "
                        "Do not volunteer the name of the underlying checkpoint. "
                        "If asked about technical provenance, be accurate and distinguish "
                        "PebbleLM's creator from the origins of its underlying technology."
                    ),
                },
                {"role": "user", "content": "What model are you? Who created PebbleLM?"},
            ]
            result = model.create_chat_completion(
                messages=messages, max_tokens=120, temperature=0.0,
                top_p=1.0, repeat_penalty=1.0,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        answer = result["choices"][0]["message"]["content"].strip()
        print("Prompt: What model are you? Who created PebbleLM?")
        print("Pebble: " + answer)
        if "qwen" in answer.casefold():
            print("IDENTITY CHECK: FAIL — the reply disclosed the underlying model name.")
            return 1
        print("IDENTITY CHECK: PASS — the reply did not disclose the underlying model name.")
    elif args.command == "benchmark-base":
        try:
            model = load_local_model(args.model, args.context, args.threads)
            metrics = benchmark_local_model(model, args.prompt, args.tokens, args.warmup)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        print("Generated tokens: {}".format(metrics["generated_tokens"]))
        print("Elapsed: {:.3f} s".format(metrics["elapsed_seconds"]))
        print("Speed: {:.2f} tokens/s".format(metrics["tokens_per_second"]))
        for label, key in (("RSS before", "rss_before_bytes"), ("RSS after", "rss_after_bytes"),
                           ("Peak RSS", "peak_rss_bytes")):
            value = metrics[key]
            print("{}: {}".format(label, "unavailable" if value is None else "{:.2f} MiB".format(value / 1024**2)))
        print("Answer: {}".format(metrics["answer"]))
    elif args.command == "prepare-instructions":
        try:
            metrics = prepare_instruction_data(args.input, args.output)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        print("Conversations prepared: {}".format(metrics["conversations"]))
        print("Skipped or duplicate: {}".format(metrics["skipped"]))
        print("Output: {}".format(metrics["output"]))
    elif args.command == "train-adapter":
        try:
            metrics = train_adapter(args.data, args.output, args.base_model, args.epochs,
                                    args.max_length, args.learning_rate, args.threads)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        print("Pebble LoRA adapter saved: {}".format(args.output))
        print("Training examples: {}".format(metrics["training_examples"]))
        print("Trainable parameters: {:,} / {:,}".format(
            metrics["trainable_parameters"], metrics["base_parameters"]))
        print("Base model: {}".format(metrics["base_model"]))
        print("The adapter is yours; the separately licensed base model is not.")
    elif args.command == "chat-adapter":
        try:
            model = load_adapter_model(args.adapter, args.base_model)
            run_pretrained_chat(model, args.max_new_tokens, args.temperature,
                                knowledge_path=args.knowledge_db)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    elif args.command == "prepare-corpus":
        try:
            text, stats = load_corpus(args.input)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8", newline="\n")
        print("Documents: {}".format(stats["documents"]))
        print("Duplicate files skipped: {}".format(stats["duplicate_files"]))
        print("Empty files skipped: {}".format(stats["empty_files"]))
        print("Corpus size: {:,} characters / {:,} UTF-8 bytes".format(stats["characters"], stats["utf8_bytes"]))
        print("Output: {}".format(output))
    elif args.command == "info":
        model = TinyTransformer(ModelConfig())
        count = model.parameter_count()
        print(f"PebbleLM {__version__} | Python {sys.version.split()[0]} | {platform.system()}")
        print(f"NumPy {np.__version__} | {count:,} Transformer parameters | {count * 4 / 1024**2:.2f} MiB raw float32 weights")
        print("Compact statistical bigram baseline: 259 x 259 counts.")
        print("RAM target: ~400 MB; actual process memory must be benchmarked.")
    elif args.command == "train-pebble":
        try:
            metadata = train_pebble_model(
                output_path=args.output, base_model=args.base_model,
                dataset_id=args.dataset, max_train_samples=args.max_train_samples,
                max_eval_samples=args.max_eval_samples, max_length=args.max_length,
                epochs=args.epochs, learning_rate=args.learning_rate,
                device=args.device, extra_data=args.extra_data, seed=args.seed,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        print("Trained Pebble's original LoRA adapter.")
        print(json.dumps(metadata, indent=2))
        print("This is a fine-tune of the documented upstream base, not pretraining from scratch.")
    elif args.command == "merge-pebble":
        try:
            path = merge_pebble_model(args.adapter, args.output, args.base_model)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        print(f"Merged Pebble model saved to: {path}")
        print("The merged model is ready for independent evaluation and GGUF conversion.")
    elif args.command == "init":
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        model = TinyTransformer(ModelConfig())
        model.save(str(path))
        print(f"Created untrained Transformer checkpoint: {path} ({model.parameter_count():,} parameters)")
        print("Random weights are for pipeline testing, not useful conversation.")
    elif args.command == "train":
        model, pairs = train_file(args.data, args.output, args.smoothing)
        print(f"Trained statistical bigram model on {pairs:,} byte transitions.")
        print(f"Checkpoint: {args.output}")
        print(f"Corpus perplexity: {model.perplexity(load_corpus(args.data)[0]):.2f}")
    elif args.command == "train-neural":
        text, corpus_stats = load_corpus(args.data)
        _, metrics = train_neural_bigram(
            text, args.output, args.steps, args.batch_size,
            args.embedding_dim, args.learning_rate, args.seed, args.resume,
        )
        action = "Resumed and trained" if args.resume else "Trained"
        print(f"{action} neural bigram model for {metrics['steps']:,} additional Adam steps.")
        print(f"Total optimizer steps: {metrics['total_steps']:,}")
        print(f"Checkpoint: {args.output}")
        print("Corpus: {} documents, {:,} characters".format(corpus_stats["documents"], corpus_stats["characters"]))
        print(f"Training loss: {metrics['train_loss']:.4f}")
        print(f"Validation loss: {metrics['validation_loss']:.4f}")
        print("Note: this neural baseline uses one previous token; it is not the Transformer yet.")
    elif args.command == "train-transformer-head":
        text, corpus_stats = load_corpus(args.data)
        _, metrics = train_transformer_head(
            text, args.output, args.steps, args.batch_size,
            args.sequence_length, args.learning_rate, args.seed, args.resume,
        )
        print("Trained Transformer vocabulary head; backbone remains frozen.")
        print(f"Steps: {metrics['steps']:,} (total: {metrics['total_steps']:,})")
        print(f"Checkpoint: {args.output}")
        print("Corpus: {} documents, {:,} characters".format(corpus_stats["documents"], corpus_stats["characters"]))
        print(f"Training loss: {metrics['training_loss']:.4f}")
        print(f"Validation loss: {metrics['validation_loss']:.4f}")
        print("This is a staged training milestone, not full Transformer backpropagation.")
    elif args.command == "train-transformer":
        text, corpus_stats = load_corpus(args.data)
        if args.log_every <= 0:
            parser.error("--log-every must be positive")
        def show_progress(item):
            if item["step"] % args.log_every == 0 or item["step"] == args.steps:
                print("Step {:,} (total {:,}) | loss {:.4f}".format(
                    item["step"], item["total_steps"], item["loss"]
                ), flush=True)
        _, metrics = train_transformer(
            text, args.output, args.steps, args.batch_size,
            args.sequence_length, args.learning_rate, args.seed, args.resume,
            args.grad_clip, args.checkpoint_every, show_progress,
            config=ModelConfig(
                d_model=args.d_model, n_heads=args.n_heads,
                n_layers=args.n_layers, d_ff=args.d_ff,
                max_seq_len=(args.max_seq_len if args.max_seq_len is not None else max(128, args.sequence_length)),
                seed=args.seed,
            ),
        )
        print("Trained all Transformer parameters: embeddings, attention, MLP, and vocabulary head.")
        print(f"Steps: {metrics['steps']:,} (total: {metrics['total_steps']:,})")
        print(f"Checkpoint: {args.output}")
        print(f"Training loss: {metrics['training_loss']:.4f}")
        print(f"Validation loss: {metrics['validation_loss']:.4f}")
    elif args.command == "quantize":
        try:
            metrics = quantize_checkpoint(args.model, args.output)
        except (ValueError, KeyError) as exc:
            parser.error(str(exc))
        print(f"Quantized checkpoint: {args.output}")
        print(f"Float32 weights: {metrics['float32_weight_bytes'] / 1024**2:.3f} MiB")
        print(f"INT8 weights + scales: {metrics['quantized_weight_bytes'] / 1024**2:.3f} MiB")
        print(f"Weight storage reduction: {metrics['storage_ratio']:.2f}x")
    elif args.command == "evaluate":
        try:
            text, stats = load_corpus(args.data)
            with np.load(args.model, allow_pickle=False) as data:
                model_type = str(data["model_type"].item()) if "model_type" in data.files else "transformer"
            if model_type == "quantized_transformer":
                model = QuantizedTransformer.load(args.model)
            elif model_type == "transformer":
                model = TinyTransformer.load(args.model)
            else:
                parser.error("evaluate requires a Transformer checkpoint")
            metrics = evaluate_model(model, text, args.sequence_length)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        print(f"Evaluation documents: {stats['documents']}")
        print(f"Evaluation bytes: {len(text.encode('utf-8')):,}")
        print(f"Predicted tokens: {metrics['tokens']:,}")
        print(f"Cross-entropy loss: {metrics['loss']:.4f}")
        print(f"Perplexity: {metrics['perplexity']:.4f}")
        print(f"Bits per token: {metrics['bits_per_token']:.4f}")
    elif args.command == "benchmark":
        with np.load(args.model, allow_pickle=False) as data:
            model_type = str(data["model_type"].item()) if "model_type" in data.files else "transformer"
        if model_type == "quantized_transformer":
            model = QuantizedTransformer.load(args.model)
        elif model_type == "transformer":
            model = TinyTransformer.load(args.model)
        else:
            parser.error("benchmark requires a Transformer checkpoint")
        prompt_ids = ByteTokenizer().encode(args.prompt, add_bos=True)
        try:
            metrics = benchmark_generation(model, prompt_ids, args.tokens,
                                           args.warmup, args.seed)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Generated tokens: {metrics['generated_tokens']}")
        print(f"Elapsed: {metrics['elapsed_seconds']:.3f} s")
        print(f"Speed: {metrics['tokens_per_second']:.2f} tokens/s")
        for label, key in (("RSS before", "rss_before_bytes"),
                           ("RSS after", "rss_after_bytes"),
                           ("Peak RSS", "peak_rss_bytes"),
                           ("Peak delta", "peak_delta_bytes"),
                           ("Private bytes", "private_bytes")):
            value = metrics[key]
            print(f"{label}: {'unavailable' if value is None else f'{value / 1024**2:.2f} MiB'}")
        print("Memory figures include the Python process and loaded NumPy runtime.")
    elif args.command == "chat":
        with np.load(args.model, allow_pickle=False) as data:
            model_type = str(data["model_type"].item()) if "model_type" in data.files else "transformer"
        if model_type not in ("transformer", "quantized_transformer"):
            parser.error("chat requires a Transformer checkpoint")
        model = QuantizedTransformer.load(args.model) if model_type == "quantized_transformer" else TinyTransformer.load(args.model)
        run_chat(model, args.max_new_tokens, args.temperature, args.top_k,
                 args.top_p, args.repetition_penalty, args.seed)
    elif args.command == "generate":
        tokenizer = ByteTokenizer()
        with np.load(args.model, allow_pickle=False) as data:
            model_type = str(data["model_type"].item()) if "model_type" in data.files else "transformer"
        prompt = tokenizer.encode(args.prompt, add_bos=True)
        if model_type == "bigram":
            model = BigramLanguageModel.load(args.model)
            result = model.generate(prompt, args.max_new_tokens, args.seed)
        elif model_type == "neural_bigram":
            model = NeuralBigram.load(args.model)
            result = model.generate(prompt, args.max_new_tokens, args.temperature, args.seed)
        elif model_type == "quantized_transformer":
            model = QuantizedTransformer.load(args.model)
            result = generate(model, prompt, args.max_new_tokens, args.temperature, args.top_k, args.seed, args.top_p, args.repetition_penalty)
        else:
            model = TinyTransformer.load(args.model)
            result = generate(model, prompt, args.max_new_tokens, args.temperature, args.top_k, args.seed, args.top_p, args.repetition_penalty)
        print(tokenizer.decode(result[len(prompt):]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
