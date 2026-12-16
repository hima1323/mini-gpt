import json

from minigpt.config import Config, ModelConfig, TrainConfig
from minigpt.data import prepare
from minigpt.sample import generate_text
from minigpt.tokenizer import load_tokenizer
from minigpt.train import train
from minigpt.utils import load_checkpoint
from minigpt.viz import attention_maps, plot_loss

from .conftest import SAMPLE_TEXT


def _cfg(tmp_path, **train_kw) -> Config:
    return Config(
        model=ModelConfig(block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0),
        train=TrainConfig(
            data_dir=str(tmp_path / "data"),
            out_dir=str(tmp_path / "run"),
            batch_size=8,
            max_iters=60,
            lr_decay_iters=60,
            warmup_iters=5,
            eval_interval=20,
            eval_iters=4,
            log_interval=10,
            device="cpu",
            learning_rate=3e-3,
            **train_kw,
        ),
    )


def test_end_to_end(tmp_path):
    prepare(tmp_path / "data", "char", text=SAMPLE_TEXT)
    result = train(_cfg(tmp_path))
    assert result["val"] < 2.5  # starts near ln(vocab) = 3.2

    run = tmp_path / "run"
    evals = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in evals if r["kind"] == "eval"] == [0, 20, 40, 60]
    assert plot_loss(run / "log.jsonl", tmp_path / "loss.png").stat().st_size > 1000

    model, ckpt = load_checkpoint(run / "ckpt.pt")
    tok = load_tokenizer(tmp_path / "data" / "tokenizer.json")
    text = generate_text(model, tok, "All:", max_new_tokens=40, seed=1)
    assert text.startswith("All:") and len(text) == 44
    assert generate_text(model, tok, "All:", 40, seed=1) == text  # seeded runs repeat

    maps, tokens = attention_maps(model, tok, "First Citizen:")
    assert len(maps) == 2 and maps[0].shape == (2, len(tokens), len(tokens))


def test_resume_continues(tmp_path):
    prepare(tmp_path / "data", "char", text=SAMPLE_TEXT)
    train(_cfg(tmp_path))
    cfg = _cfg(tmp_path)
    cfg.train.max_iters = 80
    cfg.train.lr_decay_iters = 80
    train(cfg, resume=str(tmp_path / "run" / "ckpt.pt"))
    _, ckpt = load_checkpoint(tmp_path / "run" / "ckpt.pt")
    assert ckpt["iter"] >= 60
