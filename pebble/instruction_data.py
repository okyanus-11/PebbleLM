"""Prepare deduplicated local chat transcripts for instruction tuning."""
import json
from pathlib import Path


def _normalize(value):
    messages = value.get("messages") if isinstance(value, dict) else value
    if not isinstance(messages, list):
        return None
    clean = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role"), item.get("content")
        if role in {"user", "assistant", "system"} and isinstance(content, str) and content.strip():
            clean.append({"role": role, "content": content.strip()})
    if not any(x["role"] == "user" for x in clean):
        return None
    if not any(x["role"] == "assistant" for x in clean):
        return None
    return {"messages": clean}


def prepare_instruction_data(source, destination):
    source = Path(source).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"Training data not found: {source}")
    files = [source] if source.is_file() else sorted(
        p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".jsonl"})
    seen, rows, skipped = set(), [], 0
    for file in files:
        if file.suffix.lower() == ".jsonl":
            values = []
            for line_no, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    values.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{file}:{line_no}: invalid JSON: {exc}") from exc
        else:
            values = [json.loads(file.read_text(encoding="utf-8-sig"))]
        for value in values:
            item = _normalize(value)
            if item is None:
                skipped += 1
                continue
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            rows.append(item)
    output = Path(destination).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    temporary.replace(output)
    return {"conversations": len(rows), "skipped": skipped, "output": str(output)}
