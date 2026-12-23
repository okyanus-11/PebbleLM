"""Small, dependency-free helpers for the PebbleLM Space."""

from __future__ import annotations

from typing import Any


def build_messages(
    history: Any,
    message: str,
    system_prompt: str,
    *,
    max_history_messages: int = 12,
    max_message_chars: int = 4000,
) -> list[dict[str, str]]:
    """Build a bounded ChatML-style message list from Gradio chat history."""
    normalized: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt}
    ]

    items = history if isinstance(history, list) else []
    for item in items[-max_history_messages:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue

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
