"""Small, dependency-free helpers for the PebbleLM Space."""

from __future__ import annotations

from typing import Any


def _text_from_content(content: Any) -> str | None:
    """Extract plain text from legacy strings or Gradio 6 content blocks."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = [
            block["text"]
            for block in content
            if (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
        ]
        return "\n".join(text_parts) if text_parts else None

    return None


def build_messages(
    history: Any,
    message: str,
    system_prompt: str,
    *,
    max_history_messages: int = 12,
    max_message_chars: int = 4000,
) -> list[dict[str, str]]:
    """Build bounded model messages from Gradio 6's OpenAI-style history."""
    normalized: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt}
    ]

    items = history if isinstance(history, list) else []
    for item in items[-max_history_messages:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        if role not in {"user", "assistant"}:
            continue

        content = _text_from_content(item.get("content"))
        if content:
            content = content.strip()
            if content:
                normalized.append(
                    {"role": role, "content": content[-max_message_chars:]}
                )

    current_message = message if isinstance(message, str) else str(message)
    normalized.append(
        {
            "role": "user",
            "content": current_message.strip()[-max_message_chars:],
        }
    )
    return normalized
