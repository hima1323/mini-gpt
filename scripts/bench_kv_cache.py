"""Measure sampling speed with and without the KV cache.

Example:
    python scripts/bench_kv_cache.py --ckpt checkpoints/shakespeare-char-cpu.pt --tokens 500
"""

from __future__ import annotations

import argparse
import time

import torch

from minigpt.utils import load_checkpoint, pick_device


def bench(model, tokens: int, use_cache: bool, device: str, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)
        g = torch.Generator(device="cpu").manual_seed(0)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model.generate(idx, tokens, temperature=0.8, top_k=40, use_cache=use_cache, generator=g)
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", default="checkpoints/shakespeare-char-cpu.pt")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    device = pick_device(a.device)
    dev = device.type
    model, _ = load_checkpoint(a.ckpt, device=device)
    model.eval()
    with torch.no_grad():
        bench(model, 20, True, dev, 1)  # warm-up
        for use_cache in (False, True):
            t = bench(model, a.tokens, use_cache, dev, a.repeats)
            label = "with cache   " if use_cache else "without cache"
            print(f"{label}: {t:.2f} s for {a.tokens} tokens ({a.tokens / t:,.0f} tokens/s)")


if __name__ == "__main__":
    main()
