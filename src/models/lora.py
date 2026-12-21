"""Member 3: Pure-PyTorch Low-Rank Adaptation (LoRA) module for Vision Transformer attention layers."""

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear layer with trainable low-rank matrices A and B (B initialized to 0)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        raise NotImplementedError("M3: implement LoRALinear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("M3: implement LoRALinear.forward")


def inject_vit_lora(vit_model: nn.Module, r: int = 8, alpha: float = 16.0) -> nn.Module:
    """Freeze backbone and replace each Transformer block's attn.qkv with LoRALinear."""
    raise NotImplementedError("M3: implement inject_vit_lora")
