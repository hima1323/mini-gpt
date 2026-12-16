"""Plots: training curves and attention heatmaps."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

INK, MUTED, ACCENT, ACCENT2 = "#1f2328", "#6e7781", "#0969da", "#bc4c00"


def display_char(ch: str) -> str:
    """Visible stand-ins for whitespace in axis labels."""
    return {" ": "\u2423", "\n": "\u21b5", "\t": "\u21e5"}.get(ch, ch)


def read_log(path: str | Path) -> tuple[list[dict], list[dict]]:  # type: ignore[type-arg]
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [r for r in rows if r["kind"] == "train"], [r for r in rows if r["kind"] == "eval"]


def plot_loss(log_path: str | Path, out_path: str | Path, title: str = "Training curve") -> Path:
    train, evals = read_log(log_path)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.plot(
        [r["iter"] for r in train],
        [r["loss"] for r in train],
        color=ACCENT,
        alpha=0.25,
        lw=1,
        label="train (batch)",
    )
    ax.plot(
        [r["iter"] for r in evals],
        [r["train"] for r in evals],
        color=ACCENT,
        lw=2,
        marker="o",
        ms=3,
        label="train (eval)",
    )
    ax.plot(
        [r["iter"] for r in evals],
        [r["val"] for r in evals],
        color=ACCENT2,
        lw=2,
        marker="o",
        ms=3,
        label="validation",
    )
    best = min(evals, key=lambda r: r["val"])
    ax.annotate(
        f"best val {best['val']:.3f}",
        (best["iter"], best["val"]),
        xytext=(-10, 18),
        textcoords="offset points",
        ha="right",
        color=ACCENT2,
        fontsize=9,
    )
    ax.set_xlabel("iteration")
    ax.set_ylabel("cross-entropy loss (nats)")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#d0d7de", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def attention_figure(weights: torch.Tensor, tokens: list[str], title: str = ""):  # type: ignore[no-untyped-def]
    """Heatmap of one head: rows are queries, columns are keys."""
    w = weights.detach().float().cpu().numpy().copy()
    n = len(tokens)
    w[np.triu_indices(n, k=1)] = np.nan  # future positions: masked, drawn blank
    size = min(9.0, max(4.0, 0.28 * n + 1.5))
    fig, ax = plt.subplots(figsize=(size, size), dpi=120)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")
    ax.imshow(w, cmap=cmap, vmin=0.0, vmax=max(1e-6, float(np.nanmax(w))))
    labels = [display_char(t) for t in tokens]
    if n <= 64:
        ax.set_xticks(range(n), labels, fontsize=7)
        ax.set_yticks(range(n), labels, fontsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("key (attended to)")
    ax.set_ylabel("query (current position)")
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    fig.tight_layout()
    return fig


@torch.no_grad()
def attention_maps(model, tok, text: str) -> tuple[list[torch.Tensor], list[str]]:  # type: ignore[no-untyped-def]
    """Attention weights for every layer, shape ``(heads, T, T)`` each."""
    device = next(model.parameters()).device
    ids = tok.encode(text)[-model.cfg.block_size :]
    model.eval()
    out = model(torch.tensor([ids], device=device), return_attentions=True)
    return [a[0] for a in out.attentions], [tok.decode([i]) for i in ids]


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Plot a training log")
    p.add_argument("log", help="runs/<name>/log.jsonl")
    p.add_argument("--out", default="assets/loss.png")
    p.add_argument("--title", default="Training curve")
    args = p.parse_args(argv)
    print(plot_loss(args.log, args.out, args.title))


if __name__ == "__main__":
    main()
