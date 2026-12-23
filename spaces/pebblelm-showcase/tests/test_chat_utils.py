import unittest

from chat_utils import build_messages


class BuildMessagesTests(unittest.TestCase):
    def test_adds_system_and_current_user_message(self):
        result = build_messages([], "Hello", "You are Pebble.")
        self.assertEqual(
            result,
            [
                {"role": "system", "content": "You are Pebble."},
                {"role": "user", "content": "Hello"},
            ],
        )

    def test_ignores_invalid_history_items(self):
        result = build_messages(
            [
                {"role": "user", "content": "Hi"},
                {"role": "tool", "content": "internal"},
                {"role": "assistant", "content": ["not", "text"]},
                "invalid",
            ],
            "Next",
            "system",
        )
        self.assertEqual(
            result,
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "Hi"},
                {"role": "user", "content": "Next"},
            ],
        )

    def test_accepts_gradio6_structured_text_content(self):
        result = build_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "  Hi from Gradio 6  "},
                        {"type": "image", "image": "ignored"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hello back"}],
                },
            ],
            "Next",
            "system",
        )
        self.assertEqual(
            result,
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "Hi from Gradio 6"},
                {"role": "assistant", "content": "Hello back"},
                {"role": "user", "content": "Next"},
            ],
        )

    def test_bounds_history_and_message_lengths(self):
        history = [
            {"role": "user", "content": f"message-{index}"}
            for index in range(5)
        ]
        result = build_messages(
            history,
            "x" * 20,
            "system",
            max_history_messages=2,
            max_message_chars=5,
        )
        self.assertEqual(
            result[1:],
            [
                {"role": "user", "content": "age-3"},
                {"role": "user", "content": "age-4"},
                {"role": "user", "content": "xxxxx"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
