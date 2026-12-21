"""Member 4: Day-1 shared trainer interface, AMP/GradScaler safety, param-group split, and WandB logging."""

import os
import sys
from typing import Any, Dict

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


def assert_pytorch_only() -> None:
    """Fail fast if TensorFlow or Keras is ever imported."""
    assert "tensorflow" not in sys.modules and "keras" not in sys.modules, "PyTorch-only course rule!"


def train_and_eval(model, data: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Shared Day-1 contract agreed across all 4 members.

    Expected return dict keys:
      exp, data, seed, val_acc, test_acc, test_f1, trainable_pct, sec
    """
    assert_pytorch_only()
    raise NotImplementedError("M4: implement step-budget trainer, param-group split, AMP, and WandB logging")
