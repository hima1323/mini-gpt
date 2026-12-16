"""Device selection, precision and checkpoints."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from .config import Config, ModelConfig
from .model import GPT


def pick_device(requested: str = "auto") -> torch.device:
    """CUDA first, then Apple MPS, then CPU, unless a device is named."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    if requested != "auto":
        return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[requested]
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def autocast(device: torch.device, dtype: torch.dtype):  # type: ignore[no-untyped-def]
    """Mixed precision on CUDA only; MPS and CPU run in full precision."""
    if device.type == "cuda" and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def cosine_lr(it: int, lr: float, min_lr: float, warmup: int, decay_iters: int) -> float:
    """Linear warm-up, then cosine decay to ``min_lr``, then flat."""
    if it < warmup:
        return lr * (it + 1) / (warmup + 1)
    if it >= decay_iters:
        return min_lr
    ratio = (it - warmup) / max(1, decay_iters - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (lr - min_lr)


def save_checkpoint(
    path: str | Path, model: GPT, optimizer: Any, cfg: Config, it: int, best_val: float
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": _unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "config": cfg.to_dict(),
            "iter": it,
            "best_val_loss": best_val,
        },
        tmp,
    )
    tmp.replace(path)  # atomic, so a crash never leaves a half-written file


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[GPT, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    model = GPT(cfg.model)
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.to(device)
    return model, ckpt


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def model_from_config(cfg: ModelConfig) -> GPT:
    return GPT(cfg)
