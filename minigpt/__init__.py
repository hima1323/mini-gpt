"""mini-gpt: a GPT-style language model written from scratch in PyTorch."""

from .config import Config, ModelConfig, TrainConfig, load_config
from .model import GPT, sample_next

__all__ = ["GPT", "Config", "ModelConfig", "TrainConfig", "load_config", "sample_next"]
__version__ = "0.1.0"
