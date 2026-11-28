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
from .tokenizer import ByteTokenizer
from .training import train_file


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pebble", description="Tiny local language model tools")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info")
    init = sub.add_parser("init")
    init.add_argument("--output", default="models/pebble-tiny.npz")
    train = sub.add_parser("train", help="Train the compact byte-level model on a local text file")
    train.add_argument("--data", required=True, help="UTF-8 text corpus")
    train.add_argument("--output", default="models/pebble-bigram.npz")
    train.add_argument("--smoothing", type=float, default=0.1)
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
        print("Compact bigram baseline: 259 x 259 counts (~262 KiB as uint32).")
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
        print(f"Trained compact bigram model on {pairs:,} byte transitions.")
        print(f"Checkpoint: {args.output}")
        print(f"Corpus perplexity: {model.perplexity(Path(args.data).read_text(encoding='utf-8')):.2f}")
        print("This is a statistical baseline; Transformer gradient training is still on the roadmap.")
    elif args.command == "generate":
        tokenizer = ByteTokenizer()
        with np.load(args.model, allow_pickle=False) as data:
            is_bigram = "model_type" in data.files and str(data["model_type"].item()) == "bigram"
        prompt = tokenizer.encode(args.prompt, add_bos=True)
        if is_bigram:
            model = BigramLanguageModel.load(args.model)
            result = model.generate(prompt, args.max_new_tokens, args.seed)
        else:
            model = TinyTransformer.load(args.model)
            result = generate(model, prompt, args.max_new_tokens, args.temperature, args.top_k, args.seed)
        print(tokenizer.decode(result[len(prompt):]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
