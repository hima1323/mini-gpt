"""Training loop: gradient accumulation, cosine schedule, AMP, checkpoints.

Usage::

    python -m minigpt.train --config configs/shakespeare_char.toml
    python -m minigpt.train --config configs/shakespeare_char.toml --set train.max_iters=500
    python -m minigpt.train --resume runs/shakespeare-char/ckpt.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .config import Config, load_config
from .data import TokenDataset
from .model import GPT
from .tokenizer import load_tokenizer
from .utils import autocast, cosine_lr, load_checkpoint, pick_device, pick_dtype, save_checkpoint


@torch.no_grad()
def estimate_loss(model: GPT, splits: dict[str, TokenDataset], cfg: Config, device, ctx) -> dict[str, float]:  # type: ignore[no-untyped-def]
    """Mean loss over ``eval_iters`` random batches per split, with a fixed seed."""
    model.eval()
    gen = torch.Generator().manual_seed(cfg.train.seed)
    out = {}
    for name, ds in splits.items():
        losses = torch.zeros(cfg.train.eval_iters)
        for k in range(cfg.train.eval_iters):
            x, y = ds.get_batch(cfg.train.batch_size, device, gen)
            with ctx:
                losses[k] = model(x, y).loss.item()  # type: ignore[union-attr]
        out[name] = losses.mean().item()
    model.train()
    return out


def train(cfg: Config, resume: str | None = None) -> dict[str, float]:
    t = cfg.train
    torch.manual_seed(t.seed)
    device = pick_device(t.device)
    dtype = pick_dtype(device, t.dtype)
    ctx = autocast(device, dtype)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(t.data_dir)
    tok = load_tokenizer(data_dir / "tokenizer.json")
    cfg.model.vocab_size = tok.vocab_size
    splits = {
        "train": TokenDataset(data_dir / "train.bin", cfg.model.block_size),
        "val": TokenDataset(data_dir / "val.bin", cfg.model.block_size),
    }

    start_iter, best_val = 0, float("inf")
    if resume:
        model, ckpt = load_checkpoint(resume, device)
        cfg.model = model.cfg
        start_iter, best_val = ckpt["iter"] + 1, ckpt["best_val_loss"]
    else:
        model = GPT(cfg.model).to(device)
        ckpt = None
    optimizer = model.configure_optimizer(t.weight_decay, t.learning_rate, (t.beta1, t.beta2), device.type)
    if ckpt is not None and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    # A GradScaler is only needed for float16; bfloat16 has float32's range.
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    run_model = torch.compile(model) if t.compile else model

    out_dir = Path(t.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    log_path = out_dir / "log.jsonl"
    if not resume and log_path.exists():
        log_path.unlink()

    tokens_per_iter = t.batch_size * t.grad_accum_steps * cfg.model.block_size
    print(
        f"device={device} dtype={str(dtype).removeprefix('torch.')} "
        f"params={model.num_params() / 1e6:.2f}M tokens/iter={tokens_per_iter:,}"
    )

    x, y = splits["train"].get_batch(t.batch_size, device)
    last = time.perf_counter()
    losses: dict[str, float] = {}
    for it in range(start_iter, t.max_iters + 1):
        lr = cosine_lr(it, t.learning_rate, t.min_lr, t.warmup_iters, t.lr_decay_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if it % t.eval_interval == 0 or it == t.max_iters:
            losses = estimate_loss(run_model, splits, cfg, device, ctx)
            print(f"step {it:>5}: train {losses['train']:.4f}  val {losses['val']:.4f}")
            _log(log_path, {"iter": it, "kind": "eval", **losses, "lr": lr})
            if losses["val"] < best_val or t.always_save_checkpoint:
                best_val = min(best_val, losses["val"])
                if it > 0:
                    save_checkpoint(out_dir / "ckpt.pt", model, optimizer, cfg, it, best_val)
            if it == t.max_iters:
                break

        for _ in range(t.grad_accum_steps):
            with ctx:
                loss = run_model(x, y).loss / t.grad_accum_steps
            # Fetch the next batch while the GPU works on this one.
            x, y = splits["train"].get_batch(t.batch_size, device)
            scaler.scale(loss).backward()
        if t.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if it % t.log_interval == 0:
            now = time.perf_counter()
            dt = (now - last) / (t.log_interval if it > start_iter else 1)
            last = now
            train_loss = loss.item() * t.grad_accum_steps
            print(f"iter {it:>5}: loss {train_loss:.4f}  {dt * 1000:.0f} ms/iter  lr {lr:.2e}")
            _log(
                log_path,
                {"iter": it, "kind": "train", "loss": train_loss, "lr": lr, "ms_per_iter": dt * 1000},
            )

    return {"best_val_loss": best_val, **losses}


def _log(path: Path, record: dict) -> None:  # type: ignore[type-arg]
    with path.open("a") as fh:
        fh.write(json.dumps(record) + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train a mini GPT")
    p.add_argument("--config", help="TOML preset, e.g. configs/shakespeare_char.toml")
    p.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE", help="override config values")
    p.add_argument("--resume", help="checkpoint to resume from")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.set)
    result = train(cfg, resume=args.resume)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
