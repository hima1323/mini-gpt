import pytest
import torch

from minigpt.config import ModelConfig
from minigpt.model import GPT


@pytest.fixture
def tiny_cfg() -> ModelConfig:
    return ModelConfig(vocab_size=17, block_size=16, n_layer=2, n_head=2, n_embd=16, dropout=0.0)


@pytest.fixture
def tiny_model(tiny_cfg: ModelConfig) -> GPT:
    torch.manual_seed(0)
    return GPT(tiny_cfg).eval()


SAMPLE_TEXT = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
    "All:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die than to famish?\n"
) * 20
