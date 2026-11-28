"""Simple local multi-turn chat loop for Transformer checkpoints."""
from .generation import generate
from .tokenizer import BOS, ByteTokenizer


def build_prompt(history, user_message, max_seq_len, tokenizer=None):
    """Encode recent complete turns plus the new user message within context."""
    if max_seq_len < 2:
        raise ValueError("max_seq_len must be at least 2")
    tokenizer = tokenizer or ByteTokenizer()
    turns = list(history) + [(user_message, None)]

    while turns:
        pieces = []
        for user_text, assistant_text in turns:
            pieces.append(f"User: {user_text}\nAssistant:")
            if assistant_text is not None:
                pieces[-1] += f" {assistant_text}\n"
        encoded = [BOS] + tokenizer.encode("\n".join(pieces))
        if len(encoded) <= max_seq_len:
            return encoded
        if len(turns) > 1:
            turns.pop(0)
        else:
            # Keep the most recent tail of an oversized current message.
            return [BOS] + encoded[-(max_seq_len - 1):]
    return [BOS]


def run_chat(model, max_new_tokens=120, temperature=0.8, top_k=40,
             top_p=0.95, repetition_penalty=1.1, seed=None,
             input_fn=input, output_fn=print):
    """Run an interactive session. Type /exit to leave and /reset to clear context."""
    tokenizer = ByteTokenizer()
    history = []
    turn = 0
    output_fn("PebbleLM local chat. Type /reset to clear history or /exit to quit.")
    while True:
        try:
            message = input_fn("You: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\\nSession ended.")
            break
        if not message.strip():
            continue
        command = message.strip().lower()
        if command in {"/exit", "/quit"}:
            output_fn("Session ended.")
            break
        if command == "/reset":
            history.clear()
            output_fn("Conversation history cleared.")
            continue

        prompt = build_prompt(history, message, model.config.max_seq_len, tokenizer)
        result = generate(model, prompt, max_new_tokens=max_new_tokens,
                          temperature=temperature, top_k=top_k,
                          seed=None if seed is None else seed + turn,
                          top_p=top_p, repetition_penalty=repetition_penalty)
        answer = tokenizer.decode(result[len(prompt):]).strip()
        output_fn(f"PebbleLM: {answer}")
        history.append((message, answer))
        turn += 1
    return history
