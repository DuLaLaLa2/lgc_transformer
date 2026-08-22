from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from new_try_src3.contrast_src.contrastive_loss import RNABindingSupConLoss  # noqa: E402


def test_loss_finite_and_zero_when_positive_insufficient():
    z = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    labels = torch.tensor([1, 0, 0, 0, 0, 0], dtype=torch.float32)
    loss = RNABindingSupConLoss(temperature=0.1)(z, labels)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0


def test_loss_lower_when_positives_are_close():
    close_z = torch.tensor(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [-1.0, 0.0],
            [0.0, -1.0],
        ],
        dtype=torch.float32,
    )
    far_z = torch.tensor(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.99, 0.01],
            [0.0, -1.0],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([1, 1, 0, 0], dtype=torch.float32)
    loss_fn = RNABindingSupConLoss(temperature=0.1)
    close_loss = loss_fn(torch.nn.functional.normalize(close_z, dim=-1), labels)
    far_loss = loss_fn(torch.nn.functional.normalize(far_z, dim=-1), labels)
    assert torch.isfinite(close_loss)
    assert torch.isfinite(far_loss)
    assert close_loss.item() < far_loss.item()

