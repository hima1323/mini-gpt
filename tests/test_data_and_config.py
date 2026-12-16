import json

import numpy as np
import pytest
import torch

from minigpt.config import Config, load_config
from minigpt.data import TokenDataset, prepare
from minigpt.tokenizer import CharTokenizer, load_tokenizer
from minigpt.utils import cosine_lr, load_checkpoint, save_checkpoint

from .conftest import SAMPLE_TEXT


def test_char_tokenizer_roundtrip(tmp_path):
    tok = CharTokenizer.from_text(SAMPLE_TEXT)
    ids = tok.encode("Speak, speak.")
    assert tok.decode(ids) == "Speak, speak."
    tok.save(tmp_path / "t.json")
    again = load_tokenizer(tmp_path / "t.json")
    assert again.encode("All:") == tok.encode("All:")
    with pytest.raises(ValueError, match="not in the vocabulary"):
        tok.encode("Z€")


def test_bpe_tokenizer_roundtrip():
    pytest.importorskip("tiktoken")
    from minigpt.tokenizer import BPETokenizer

    try:
        tok = BPETokenizer()
    except Exception as err:  # no network for the BPE files
        pytest.skip(f"tiktoken encoding unavailable: {err}")
    text = "To be, or not to be, that is the question."
    assert tok.decode(tok.encode(text)) == text
    assert tok.vocab_size == 50257


def test_prepare_and_batches(tmp_path):
    stats = prepare(tmp_path, "char", text=SAMPLE_TEXT)
    assert stats["train_tokens"] + stats["val_tokens"] == len(SAMPLE_TEXT)
    ds = TokenDataset(tmp_path / "train.bin", block_size=8)
    g = torch.Generator().manual_seed(0)
    x, y = ds.get_batch(4, generator=g)
    assert x.shape == y.shape == (4, 8)
    assert x.dtype == torch.long
    torch.testing.assert_close(x[:, 1:], y[:, :-1])  # targets are inputs shifted by one
    raw = np.fromfile(tmp_path / "train.bin", dtype=np.uint16)
    tok = load_tokenizer(tmp_path / "tokenizer.json")
    assert tok.decode(raw[:14].tolist()) == SAMPLE_TEXT[:14]


def test_dataset_too_small(tmp_path):
    np.arange(5, dtype=np.uint16).tofile(tmp_path / "x.bin")
    with pytest.raises(ValueError):
        TokenDataset(tmp_path / "x.bin", block_size=8)


def test_load_config_with_overrides(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[model]\nn_layer = 3\n[train]\nout_dir = "runs/x"\n')
    cfg = load_config(p, ["model.n_embd=96", "train.compile=true", 'train.device="cpu"'])
    assert cfg.model.n_layer == 3 and cfg.model.n_embd == 96
    assert cfg.train.compile is True and cfg.train.device == "cpu"
    assert Config.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    with pytest.raises(KeyError):
        load_config(None, ["model.nope=1"])
    with pytest.raises(ValueError):
        load_config(None, ["n_layer=1"])


def test_cosine_schedule():
    kw = dict(lr=1.0, min_lr=0.1, warmup=10, decay_iters=110)
    assert cosine_lr(0, **kw) < cosine_lr(9, **kw) < 1.0
    assert cosine_lr(10, **kw) == pytest.approx(1.0)
    assert cosine_lr(60, **kw) == pytest.approx(0.55)
    assert cosine_lr(110, **kw) == pytest.approx(0.1)
    assert cosine_lr(500, **kw) == pytest.approx(0.1)


def test_checkpoint_roundtrip(tmp_path, tiny_model, tiny_cfg):
    cfg = Config(model=tiny_cfg)
    save_checkpoint(tmp_path / "ckpt.pt", tiny_model, None, cfg, it=7, best_val=1.23)
    model, ckpt = load_checkpoint(tmp_path / "ckpt.pt")
    assert ckpt["iter"] == 7 and ckpt["best_val_loss"] == 1.23
    x = torch.randint(0, tiny_cfg.vocab_size, (1, 5))
    torch.testing.assert_close(model.eval()(x).logits, tiny_model(x).logits)
