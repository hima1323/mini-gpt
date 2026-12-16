"""Measure how much each attention head looks at line breaks.

For random windows of held-out text, report the share of attention each head
puts on any earlier newline, and on the most recent one.

    python scripts/probe_heads.py --ckpt checkpoints/shakespeare-char-cpu.pt
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from minigpt.tokenizer import CharTokenizer, load_tokenizer  # noqa: E402
from minigpt.utils import load_checkpoint  # noqa: E402
from minigpt.viz import attention_maps  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "shakespeare-char-cpu.pt"))
    p.add_argument("--text", default=str(ROOT / "data" / "shakespeare_char" / "input.txt"))
    p.add_argument("--windows", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.set_grad_enabled(False)
    model, ckpt = load_checkpoint(args.ckpt)
    model.eval()
    meta = ckpt.get("tokenizer")
    tok = CharTokenizer(meta["chars"]) if meta else load_tokenizer(Path(args.text).parent / "tokenizer.json")
    text = Path(args.text).read_text(encoding="utf-8")
    held_out = text[int(len(text) * 0.9) :]  # the validation split
    window = model.cfg.block_size
    rng = random.Random(args.seed)

    L, H = model.cfg.n_layer, model.cfg.n_head
    any_nl, last_nl = np.zeros((L, H)), np.zeros((L, H))
    count = 0
    for _ in range(args.windows):
        start = rng.randrange(0, len(held_out) - window)
        maps, toks = attention_maps(model, tok, held_out[start : start + window])
        newlines = [i for i, t in enumerate(toks) if t == "\n"]
        for q in range(len(toks)):
            before = [i for i in newlines if i <= q]
            if len(before) < 2:  # skip the partial first line
                continue
            for layer in range(L):
                w = maps[layer][:, q]  # (heads, keys)
                any_nl[layer] += w[:, before].sum(-1).numpy()
                last_nl[layer] += w[:, before[-1]].numpy()
            count += 1

    any_nl, last_nl = any_nl / count, last_nl / count
    print(f"{count:,} query positions from {args.windows} windows of held-out text\n")
    print("layer  head   on any newline   on latest newline")
    for layer in range(L):
        for h in range(H):
            flag = "  <-- line-break head" if any_nl[layer, h] > 0.5 else ""
            print(
                f"{layer + 1:>5}  {h + 1:>4}   {any_nl[layer, h]:>14.1%}   {last_nl[layer, h]:>17.1%}{flag}"
            )


if __name__ == "__main__":
    main()
