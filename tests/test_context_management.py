from __future__ import annotations

import pytest

from pebble.local_runtime import _fit_messages_to_context


class WordTokenizer:
    def tokenize(self, text, add_bos=True, special=True):
        return text.decode("utf-8").split()


def test_context_manager_keeps_system_and_latest_turn():
    model = WordTokenizer()
    messages = [{"role": "system", "content": "Keep these instructions."}]
    for index in range(12):
        messages.extend([
            {"role": "user", "content": "Old question number {} with several words.".format(index)},
            {"role": "assistant", "content": "Old answer number {} with several words.".format(index)},
        ])
    messages.append({"role": "user", "content": "LATEST QUESTION"})
    fitted = _fit_messages_to_context(model, messages, context_limit=180, max_new_tokens=20)

    assert fitted[0] == messages[0]
    assert fitted[-1] == messages[-1]
    assert len(fitted) < len(messages)


def test_context_manager_rejects_single_oversized_message():
    model = WordTokenizer()
    messages = [
        {"role": "system", "content": "System instructions."},
        {"role": "user", "content": "word " * 500},
    ]
    with pytest.raises(ValueError, match="latest message is too large"):
        _fit_messages_to_context(model, messages, context_limit=256, max_new_tokens=100)


def test_context_manager_rejects_impossible_reply_budget():
    with pytest.raises(ValueError, match="too small"):
        _fit_messages_to_context(WordTokenizer(), [{"role": "user", "content": "Hi"}],
                                context_limit=256, max_new_tokens=200)
