import pytest

from pebble.qlora_training import DEFAULT_BASE_MODEL, identity_examples, normalize_conversation


def test_default_base_is_small_instruction_checkpoint():
    assert DEFAULT_BASE_MODEL == "Qwen/Qwen2.5-0.5B-Instruct"


def test_normalize_conversation_keeps_valid_turns_and_drops_other_roles():
    result = normalize_conversation([
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "  Hello  "},
        {"role": "assistant", "content": "  Hi  "},
        {"role": "tool", "content": "not allowed"},
    ])
    assert result == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]


@pytest.mark.parametrize("messages", [
    None, [], [{"role": "user", "content": "hello"}],
    [{"role": "assistant", "content": "hello"}],
    [{"role": "user", "content": ""}, {"role": "assistant", "content": "hi"}],
])
def test_normalize_rejects_incomplete_conversations(messages):
    assert normalize_conversation(messages) is None


def test_identity_examples_are_project_specific_and_nonempty():
    examples = identity_examples()
    assert len(examples) == 12
    assert all(any(x["role"] == "user" for x in row) for row in examples)
    assert all(any(x["role"] == "assistant" for x in row) for row in examples)
    assert all("Okyanus-11" in row[0]["content"] for row in examples)
