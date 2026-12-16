import pytest
import torch

from minigpt.config import ModelConfig
from minigpt.model import GPT, sample_next


def test_forward_shapes(tiny_model, tiny_cfg):
    x = torch.randint(0, tiny_cfg.vocab_size, (3, 10))
    out = tiny_model(x, targets=x)
    assert out.logits.shape == (3, 10, tiny_cfg.vocab_size)
    assert out.loss.ndim == 0
    # Without targets only the last position is projected.
    assert tiny_model(x).logits.shape == (3, 1, tiny_cfg.vocab_size)


def test_initial_loss_near_uniform(tiny_model, tiny_cfg):
    x = torch.randint(0, tiny_cfg.vocab_size, (8, 16))
    loss = tiny_model(x, targets=x).loss.item()
    assert abs(loss - torch.log(torch.tensor(tiny_cfg.vocab_size)).item()) < 0.3


def test_causality(tiny_model, tiny_cfg):
    """Changing a future token must not change earlier logits."""
    x = torch.randint(0, tiny_cfg.vocab_size, (1, 12))
    y = x.clone()
    y[0, 8] = (y[0, 8] + 1) % tiny_cfg.vocab_size
    a = tiny_model(x, targets=x).logits
    b = tiny_model(y, targets=y).logits
    torch.testing.assert_close(a[:, :8], b[:, :8])
    assert not torch.allclose(a[:, 8:], b[:, 8:])


def test_explicit_attention_matches_fused(tiny_model, tiny_cfg):
    x = torch.randint(0, tiny_cfg.vocab_size, (2, 12))
    fused = tiny_model(x, targets=x).logits
    explicit = tiny_model(x, targets=x, return_attentions=True)
    torch.testing.assert_close(fused, explicit.logits, atol=1e-5, rtol=1e-4)
    assert len(explicit.attentions) == tiny_cfg.n_layer
    att = explicit.attentions[0]
    assert att.shape == (2, tiny_cfg.n_head, 12, 12)
    torch.testing.assert_close(att.sum(-1), torch.ones(2, tiny_cfg.n_head, 12))
    assert torch.all(att.triu(diagonal=1) == 0)  # no peeking ahead


def test_kv_cache_matches_full_forward(tiny_model, tiny_cfg):
    x = torch.randint(0, tiny_cfg.vocab_size, (2, 10))
    full = tiny_model(x, targets=x).logits
    out = tiny_model(x[:, :6])
    cache = out.cache
    steps = [out.logits[:, -1]]
    for t in range(6, 10):
        out = tiny_model(x[:, t : t + 1], cache=cache)
        cache = out.cache
        steps.append(out.logits[:, -1])
    torch.testing.assert_close(torch.stack(steps[:-1], 1), full[:, 5:9], atol=1e-5, rtol=1e-4)


def test_cached_and_uncached_greedy_agree(tiny_model, tiny_cfg):
    prompt = torch.randint(0, tiny_cfg.vocab_size, (1, 4))
    # 30 new tokens is past block_size (16), so the sliding window is exercised.
    a = tiny_model.generate(prompt, 30, temperature=0, use_cache=True)
    b = tiny_model.generate(prompt, 30, temperature=0, use_cache=False)
    assert a.shape == (1, 34)
    assert torch.equal(a, b)


def test_too_long_raises(tiny_model, tiny_cfg):
    with pytest.raises(ValueError, match="block_size"):
        tiny_model(torch.zeros(1, tiny_cfg.block_size + 1, dtype=torch.long))


def test_weight_tying(tiny_model):
    assert tiny_model.lm_head.weight.data_ptr() == tiny_model.tok_emb.weight.data_ptr()


def test_overfits_one_batch(tiny_cfg):
    torch.manual_seed(0)
    model = GPT(tiny_cfg)
    opt = model.configure_optimizer(0.0, 3e-3, (0.9, 0.99), "cpu")
    x = torch.randint(0, tiny_cfg.vocab_size, (4, 16))
    y = torch.roll(x, -1, dims=1)
    for _ in range(150):
        loss = model(x, y).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_optimizer_groups(tiny_model):
    opt = tiny_model.configure_optimizer(0.1, 1e-3, (0.9, 0.99), "cpu")
    decay, no_decay = opt.param_groups
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
    n = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n == sum(p.numel() for p in tiny_model.parameters())


def test_bad_config():
    with pytest.raises(ValueError):
        ModelConfig(n_embd=10, n_head=3)


class TestSampling:
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.5]])

    def test_greedy(self):
        assert sample_next(self.logits, temperature=0).item() == 1

    def test_top_k_one_is_greedy(self):
        g = torch.Generator().manual_seed(0)
        picks = {sample_next(self.logits, 1.0, top_k=1, generator=g).item() for _ in range(20)}
        assert picks == {1}

    def test_top_k_two(self):
        g = torch.Generator().manual_seed(0)
        picks = {sample_next(self.logits, 1.0, top_k=2, generator=g).item() for _ in range(200)}
        assert picks == {1, 2}

    def test_top_p_keeps_nucleus(self):
        # softmax ~ [0.09, 0.63, 0.23, 0.05]: top_p=0.7 keeps tokens 1 and 2.
        g = torch.Generator().manual_seed(0)
        picks = {sample_next(self.logits, 1.0, top_p=0.7, generator=g).item() for _ in range(300)}
        assert picks == {1, 2}

    def test_low_temperature_sharpens(self):
        g = torch.Generator().manual_seed(0)
        picks = [sample_next(self.logits, 0.05, generator=g).item() for _ in range(100)]
        assert picks.count(1) > 95
