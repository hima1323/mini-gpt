"""Dataset preparation and batch sampling."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import torch

from .tokenizer import BPETokenizer, CharTokenizer

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)  # noqa: S310 (fixed https URL)
    return dest


def prepare(
    out_dir: str | Path,
    tokenizer: str = "char",
    text: str | None = None,
    val_fraction: float = 0.1,
) -> dict[str, int]:
    """Tokenise the corpus and write ``train.bin``, ``val.bin`` and ``tokenizer.json``.

    If ``text`` is None the Tiny Shakespeare corpus is downloaded first.
    The last ``val_fraction`` of the text is held out, so validation is on
    passages the model has never seen.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if text is None:
        text = download(SHAKESPEARE_URL, out / "input.txt").read_text(encoding="utf-8")

    tok = CharTokenizer.from_text(text) if tokenizer == "char" else BPETokenizer()
    split = int(len(text) * (1 - val_fraction))
    train_ids = np.array(tok.encode(text[:split]), dtype=np.uint16)
    val_ids = np.array(tok.encode(text[split:]), dtype=np.uint16)
    train_ids.tofile(out / "train.bin")
    val_ids.tofile(out / "val.bin")
    tok.save(out / "tokenizer.json")
    return {"vocab_size": tok.vocab_size, "train_tokens": len(train_ids), "val_tokens": len(val_ids)}


class TokenDataset:
    """Random contiguous windows from a memory-mapped token file."""

    def __init__(self, path: str | Path, block_size: int) -> None:
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.data) <= block_size:
            raise ValueError(f"{path} has {len(self.data)} tokens, need more than {block_size}")
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self, batch_size: int, device: torch.device | str = "cpu", generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(len(self.data) - self.block_size, (batch_size,), generator=generator)
        x = torch.stack([torch.from_numpy(self.data[i : i + self.block_size].astype(np.int64)) for i in ix])
        y = torch.stack(
            [torch.from_numpy(self.data[i + 1 : i + 1 + self.block_size].astype(np.int64)) for i in ix]
        )
        device = torch.device(device)
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)
