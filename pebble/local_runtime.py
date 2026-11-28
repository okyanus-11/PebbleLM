"""Offline chat bootstrap using a compact pretrained GGUF model."""
from __future__ import annotations
import json
import os
import tempfile
import urllib.request
from pathlib import Path

MODEL_REPOSITORY = "bartowski/SmolLM2-360M-Instruct-GGUF"
MODEL_FILENAME = "SmolLM2-360M-Instruct-Q4_K_S.gguf"
MODEL_URL = f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/main/{MODEL_FILENAME}"


def download_base_model(destination=f"models/{MODEL_FILENAME}", progress=True):
    """Download the pretrained model once, installing it atomically."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 100_000_000:
        return target
    fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".part", dir=str(target.parent))
    os.close(fd)
    temporary = Path(temp_name)
    try:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "PebbleLM/0.3"})
        with urllib.request.urlopen(request, timeout=60) as response:
            total = int(response.headers.get("Content-Length", "0"))
            downloaded = 0
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    downloaded += len(chunk)
                    if progress and total:
                        print("\rDownloading: {:,}/{:,} MB ({}%)".format(
                            downloaded // 1_000_000, total // 1_000_000,
                            downloaded * 100 // total), end="", flush=True)
        if progress:
            print()
        if temporary.stat().st_size < 100_000_000:
            raise RuntimeError("Downloaded model is unexpectedly small.")
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def load_local_model(model_path, context_size=512, threads=None):
    """Load the GGUF model with CPU-only llama.cpp inference."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}. Run 'python -m pebble download-base' first.")
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional CPU runtime: python -m pip install 'llama-cpp-python>=0.3.9'"
        ) from exc
    if context_size < 256:
        raise ValueError("context_size must be at least 256")
    count = threads if threads is not None else min(4, os.cpu_count() or 2)
    if count < 1:
        raise ValueError("threads must be positive")
    return Llama(
        model_path=str(path), n_ctx=context_size, n_threads=count,
        n_threads_batch=count, n_batch=64, n_ubatch=64,
        n_gpu_layers=0, use_mmap=True, use_mlock=False, verbose=False,
    )


def save_chat(messages, destination="data/chat-history.json"):
    """Save conversation turns (excluding the system prompt) as readable JSON."""
    path = Path(destination).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [item for item in messages if item.get("role") in {"user", "assistant"}]
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def load_chat(destination, system_message):
    """Load a saved conversation after validating its message structure."""
    path = Path(destination).expanduser()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or len(payload) > 100:
        raise ValueError("Chat file must contain a list of at most 100 messages.")
    restored = [system_message]
    for item in payload:
        if (not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}
                or not isinstance(item.get("content"), str) or not item["content"].strip()):
            raise ValueError("Invalid chat message in saved file.")
        restored.append({"role": item["role"], "content": item["content"]})
    return restored


def run_pretrained_chat(model, max_new_tokens=160, temperature=0.7,
                        input_fn=input, output_fn=print):
    """Interactive multi-turn chat using the model's embedded chat template."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    system_message = {
        "role": "system",
        "content": ("You are Pebble, a helpful, capable AI assistant. Answer the user directly using your existing knowledge. "
                    "Do not say you cannot help because you are offline, and do not ask for an internet link unless the user specifically requests current or external information. "
                    "You do not have web access in this chat. If you are unsure, say so plainly instead of making things up. "
                    "Keep casual replies natural and concise; explain more when the user asks for detail.")
    }
    messages = [system_message]
    output_fn("PebbleLM offline chat. /help for commands; /exit quits.")
    while True:
        try:
            message = input_fn("You: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nSession ended.")
            break
        if not message.strip():
            continue
        command = message.strip().lower()
        if command in {"/exit", "/quit"}:
            output_fn("Session ended.")
            break
        if command == "/help":
            output_fn("Commands: /help, /reset, /save [file], /load <file>, /exit")
            continue
        if command == "/reset":
            messages = [system_message]
            output_fn("Conversation history cleared.")
            continue
        if command == "/save" or command.startswith("/save "):
            destination = message.strip()[5:].strip() or "data/chat-history.json"
            try:
                path = save_chat(messages, destination)
                output_fn(f"Conversation saved: {path}")
            except OSError as exc:
                output_fn(f"Could not save conversation: {exc}")
            continue
        if command.startswith("/load "):
            destination = message.strip()[6:].strip()
            if not destination:
                output_fn("Usage: /load <file>")
                continue
            try:
                messages = load_chat(destination, system_message)
                output_fn(f"Conversation loaded: {len(messages) - 1} messages")
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                output_fn(f"Could not load conversation: {exc}")
            continue
        messages.append({"role": "user", "content": message})
        try:
            result = model.create_chat_completion(
                messages=messages, max_tokens=max_new_tokens,
                temperature=temperature, top_p=0.9, repeat_penalty=1.08,
            )
            answer = result["choices"][0]["message"]["content"].strip()
        except Exception:
            messages.pop()
            raise
        output_fn("Pebble: " + answer)
        messages.append({"role": "assistant", "content": answer})
        while len(messages) > 9:
            del messages[1:3]
    return messages
