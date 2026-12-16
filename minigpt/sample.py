"""Generate text from a trained checkpoint.

    python -m minigpt.sample --ckpt runs/shakespeare-char/ckpt.pt --prompt "ROMEO:" \
        --tokens 500 --temperature 0.8 --top-k 40
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .tokenizer import load_tokenizer
from .utils import load_checkpoint, pick_device


def generate_text(
    model,  # type: ignore[no-untyped-def]
    tok,
    prompt: str,
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = None,
    seed: int | None = None,
    use_cache: bool = True,
) -> str:
    device = next(model.parameters()).device
    ids = tok.encode(prompt) or tok.encode("\n")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device).manual_seed(seed)
    out = model.generate(idx, max_new_tokens, temperature, top_k, top_p, use_cache, gen)
    return tok.decode(out[0].tolist())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Sample from a mini GPT checkpoint")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", help="tokenizer.json (default: from the run's data_dir)")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-cache", action="store_true", help="disable the key/value cache")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    model, ckpt = load_checkpoint(args.ckpt, device)
    tok_path = args.tokenizer or Path(ckpt["config"]["train"]["data_dir"]) / "tokenizer.json"
    tok = load_tokenizer(tok_path)
    for i in range(args.samples):
        t0 = time.perf_counter()
        seed = None if args.seed is None else args.seed + i
        text = generate_text(
            model,
            tok,
            args.prompt,
            args.tokens,
            args.temperature,
            args.top_k,
            args.top_p,
            seed,
            not args.no_cache,
        )
        dt = time.perf_counter() - t0
        print(text)
        print(
            f"\n--- sample {i + 1}: {args.tokens} tokens in {dt:.2f}s ({args.tokens / dt:.0f} tokens/s) ---\n"
        )


if __name__ == "__main__":
    main()
