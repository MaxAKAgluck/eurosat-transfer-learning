"""Member 2: Pretrained ResNet-50 transfer learning regimes and Helber et al. reproduction."""

import torch.nn as nn


def build_resnet50(regime: str = "full", num_classes: int = 10, model_name: str = "resnet50.a1_in1k") -> nn.Module:
    """Return ImageNet-pretrained ResNet-50 configured for regime in {'linear', 'partial', 'full'}."""
    raise NotImplementedError("M2: implement ResNet-50 linear, partial (layer4), and full FT builders")
