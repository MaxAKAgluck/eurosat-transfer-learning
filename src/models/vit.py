"""Member 3: Supervised ViT-S/16 and self-supervised DINOv2-S/14 transfer learning builders."""

import torch.nn as nn


def build_vit(
    backbone: str = "vit_small_patch16_224.augreg_in1k",
    regime: str = "full",
    num_classes: int = 10,
    lora_r: int = 8,
    last_blocks: int = 2,
) -> nn.Module:
    """Return pretrained ViT configured for regime in {'linear', 'partial', 'full', 'lora'}."""
    raise NotImplementedError("M3: implement ViT-S/16 and DINOv2-S/14 transfer builders")
