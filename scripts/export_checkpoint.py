"""Strip the optimiser state from a checkpoint and embed the vocabulary.

The result is small enough to commit and loads without the data folder:

    python scripts/export_checkpoint.py runs/shakespeare-char-cpu/ckpt.pt \
        checkpoints/shakespeare-char-cpu.pt --log runs/shakespeare-char-cpu/log.jsonl
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--tokenizer", help="tokenizer.json (default: the run's data_dir)")
    p.add_argument("--log", help="copy this log.jsonl to assets/ for the demo's training curve")
    p.add_argument("--half", action="store_true", help="store weights in float16")
    args = p.parse_args()

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    tok_path = Path(args.tokenizer or Path(ckpt["config"]["train"]["data_dir"]) / "tokenizer.json")
    tok = json.loads(tok_path.read_text())
    if tok["kind"] != "char":
        raise SystemExit("only character-level checkpoints carry their vocabulary")
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    if args.half:
        state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
    out = {
        "model": state,
        "optimizer": None,
        "config": ckpt["config"],
        "iter": ckpt["iter"],
        "best_val_loss": ckpt["best_val_loss"],
        "tokenizer": tok,
    }
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.dst)
    print(f"{args.dst}: {Path(args.dst).stat().st_size / 1e6:.1f} MB")
    if args.log:
        shutil.copy(args.log, Path(__file__).resolve().parents[1] / "assets" / "cpu_run_log.jsonl")


if __name__ == "__main__":
    main()
