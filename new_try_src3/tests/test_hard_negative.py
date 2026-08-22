from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from new_try_src3.contrast_src.hard_negative_mining import compute_hard_negative_mask  # noqa: E402


def test_hard_negative_definition_and_masks():
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    labels = torch.tensor([1.0, 0.0, 0.0, 1.0])
    valid = torch.tensor([True, True, True, False])
    out = compute_hard_negative_mask(labels, coords, valid, distance_cutoff=10.0)
    hard = out["hard_negative_mask"]
    easy = out["easy_negative_mask"]
    assert hard.tolist() == [False, True, False, False]
    assert easy.tolist() == [False, False, True, False]
    assert not bool(hard[0])
    assert not bool(hard[3])


def test_no_positive_protein_has_no_hard_negative():
    coords = torch.randn(4, 3)
    labels = torch.zeros(4)
    valid = torch.ones(4, dtype=torch.bool)
    out = compute_hard_negative_mask(labels, coords, valid, distance_cutoff=10.0)
    assert out["hard_negative_mask"].sum().item() == 0
    assert out["easy_negative_mask"].sum().item() == 4

