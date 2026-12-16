"""Tokenisers: a character-level one and GPT-2 BPE through tiktoken."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol


class Tokenizer(Protocol):
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


class CharTokenizer:
    """Maps every distinct character in the corpus to an integer id."""

    kind = "char"

    def __init__(self, chars: list[str]) -> None:
        if len(set(chars)) != len(chars):
            raise ValueError("characters must be unique")
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[ch] for ch in text]
        except KeyError as err:
            raise ValueError(f"character {err.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"kind": self.kind, "chars": self.chars}))


class BPETokenizer:
    """GPT-2 byte-pair encoding (50,257 tokens) via tiktoken."""

    kind = "bpe"

    def __init__(self, encoding: str = "gpt2") -> None:
        import tiktoken

        self.encoding = encoding
        self._enc = tiktoken.get_encoding(encoding)
        self.vocab_size = self._enc.n_vocab

    def encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"kind": self.kind, "encoding": self.encoding}))


def load_tokenizer(path: str | Path) -> CharTokenizer | BPETokenizer:
    meta = json.loads(Path(path).read_text())
    if meta["kind"] == "char":
        return CharTokenizer(meta["chars"])
    if meta["kind"] == "bpe":
        return BPETokenizer(meta.get("encoding", "gpt2"))
    raise ValueError(f"unknown tokenizer kind {meta['kind']!r}")
