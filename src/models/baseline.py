"""Member 1: Scratch ResNet-18 baseline adapted for 64x64 EuroSAT patches."""

import torch.nn as nn


def build_scratch_resnet18(num_classes: int = 10) -> nn.Module:
    """Return a randomly initialized ResNet-18 with a 3x3 stride-1 stem (no maxpool)."""
    raise NotImplementedError("M1: implement scratch ResNet-18 baseline")
