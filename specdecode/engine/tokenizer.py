"""A byte-level tokenizer for tiny random-weight models (tests, CPU demos).

Real models use their Hugging Face tokenizer (``AutoTokenizer``); this one only
needs ``vocab_size >= 257`` and gives the server something to stream without any
download.
"""

from __future__ import annotations


class ByteTokenizer:
    eos_token_id = 256
    chat_template = "byte-chat"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")

    def apply_chat_template(self, messages, add_generation_prompt: bool = True, tokenize: bool = True, **_):
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return self.encode(text) if tokenize else text
