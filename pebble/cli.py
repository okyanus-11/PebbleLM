import argparse
import platform
import sys
from pathlib import Path
import numpy as np
from . import __version__
from .bigram import BigramLanguageModel
from .config import ModelConfig
from .generation import generate
from .model import TinyTransformer
from .neural import NeuralBigram, train_neural_bigram
from .transformer_training import train_transformer_head, train_transformer
from .tokenizer import ByteTokenizer
from .training import train_file


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pebble", description="Tiny local language model tools")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info")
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
    full.add_argument("--learning-rate", type=float, default=0.0003)
    full.add_argument("--grad-clip", type=float, default=1.0)
    full.add_argument("--seed", type=int, default=42)
    full.add_argument("--resume", action="store_true")
    gen = sub.add_parser("generate")
    gen.add_argument("--model", required=True)
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--max-new-tokens", type=int, default=40)
    gen.add_argument("--temperature", type=float, default=0.8)
    gen.add_argument("--top-k", type=int, default=40)
    gen.add_argument("--seed", type=int)
    args = parser.parse_args(argv)

    if args.command == "info":
        model = TinyTransformer(ModelConfig())
        count = model.parameter_count()
        print(f"PebbleLM {__version__} | Python {sys.version.split()[0]} | {platform.system()}")
        print(f"NumPy {np.__version__} | {count:,} Transformer parameters | {count * 4 / 1024**2:.2f} MiB raw float32 weights")
        print("Compact statistical bigram baseline: 259 x 259 counts.")
        print("RAM target: ~400 MB; actual process memory must be benchmarked.")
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
        print(f"Corpus perplexity: {model.perplexity(Path(args.data).read_text(encoding='utf-8')):.2f}")
    elif args.command == "train-neural":
        text = Path(args.data).read_text(encoding="utf-8")
        _, metrics = train_neural_bigram(
            text, args.output, args.steps, args.batch_size,
            args.embedding_dim, args.learning_rate, args.seed, args.resume,
        )
        action = "Resumed and trained" if args.resume else "Trained"
        print(f"{action} neural bigram model for {metrics['steps']:,} additional Adam steps.")
        print(f"Total optimizer steps: {metrics['total_steps']:,}")
        print(f"Checkpoint: {args.output}")
        print(f"Training loss: {metrics['train_loss']:.4f}")
        print(f"Validation loss: {metrics['validation_loss']:.4f}")
        print("Note: this neural baseline uses one previous token; it is not the Transformer yet.")
    elif args.command == "train-transformer-head":
        text = Path(args.data).read_text(encoding="utf-8")
        _, metrics = train_transformer_head(
            text, args.output, args.steps, args.batch_size,
            args.sequence_length, args.learning_rate, args.seed, args.resume,
        )
        print("Trained Transformer vocabulary head; backbone remains frozen.")
        print(f"Steps: {metrics['steps']:,} (total: {metrics['total_steps']:,})")
        print(f"Checkpoint: {args.output}")
        print(f"Training loss: {metrics['training_loss']:.4f}")
        print(f"Validation loss: {metrics['validation_loss']:.4f}")
        print("This is a staged training milestone, not full Transformer backpropagation.")
    elif args.command == "train-transformer":
        text = Path(args.data).read_text(encoding="utf-8")
        _, metrics = train_transformer(text, args.output, args.steps, args.batch_size,
            args.sequence_length, args.learning_rate, args.seed, args.resume, args.grad_clip)
        print("Trained all Transformer parameters: embeddings, attention, MLP, and vocabulary head.")
        print(f"Steps: {metrics['steps']:,} (total: {metrics['total_steps']:,})")
        print(f"Checkpoint: {args.output}")
        print(f"Training loss: {metrics['training_loss']:.4f}")
        print(f"Validation loss: {metrics['validation_loss']:.4f}")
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
        else:
            model = TinyTransformer.load(args.model)
            result = generate(model, prompt, args.max_new_tokens, args.temperature, args.top_k, args.seed)
        print(tokenizer.decode(result[len(prompt):]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
