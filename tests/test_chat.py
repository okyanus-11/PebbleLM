import pytest

from pebble.chat import build_prompt
from pebble.tokenizer import BOS, ByteTokenizer


def test_chat_prompt_contains_recent_turns_and_current_message():
    tokenizer = ByteTokenizer()
    history = [("first question", "first answer")]
    ids = build_prompt(history, "second question", 128, tokenizer)
    text = tokenizer.decode(ids[1:])
    assert ids[0] == BOS
    assert "first question" in text
    assert "first answer" in text
    assert "second question" in text


def test_chat_prompt_drops_old_turns_to_fit_context():
    tokenizer = ByteTokenizer()
    history = [("old " * 8, "older " * 8), ("recent", "reply")]
    ids = build_prompt(history, "current", 40, tokenizer)
    assert len(ids) <= 40
    text = tokenizer.decode(ids[1:])
    assert "current" in text


def test_chat_prompt_rejects_too_small_context():
    with pytest.raises(ValueError):
        build_prompt([], "hi", 1)
