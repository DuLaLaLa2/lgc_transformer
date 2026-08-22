from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from new_try_src3.contrast_src.model import ESM2LGCContrastiveTransformer  # noqa: E402
from src.models.lgc_transformer_model import ESM2LGCTransformer  # noqa: E402


def test_none_mode_logits_match_original_baseline_with_same_weights():
    kwargs = dict(
        input_dim=12,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        ffn_dim=64,
        dropout=0.0,
        sde_dim=4,
        cutoff=30.0,
        k_neighbors=4,
    )
    baseline = ESM2LGCTransformer(**kwargs).eval()
    branch = ESM2LGCContrastiveTransformer(**kwargs, use_projection=False).eval()
    branch.load_state_dict(baseline.state_dict(), strict=False)

    x = torch.randn(2, 10, 12)
    coords = torch.randn(2, 10, 3)
    mask = torch.ones(2, 10, dtype=torch.bool)
    coord_mask = torch.ones(2, 10, dtype=torch.bool)

    with torch.no_grad():
        y_base = baseline(x=x, coords=coords, mask=mask, coord_mask=coord_mask)
        y_branch = branch(x=x, coords=coords, mask=mask, coord_mask=coord_mask)
    assert torch.allclose(y_base, y_branch, atol=1e-6)


def test_supcon_zero_weight_does_not_change_forward_logits():
    kwargs = dict(
        input_dim=12,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        ffn_dim=64,
        dropout=0.0,
        sde_dim=4,
        cutoff=30.0,
        k_neighbors=4,
    )
    no_projection = ESM2LGCContrastiveTransformer(**kwargs, use_projection=False).eval()
    with_projection = ESM2LGCContrastiveTransformer(
        **kwargs,
        use_projection=True,
        projection_hidden_dim=16,
        projection_dim=8,
        projection_dropout=0.0,
    ).eval()
    with_projection.load_state_dict(no_projection.state_dict(), strict=False)

    x = torch.randn(1, 8, 12)
    coords = torch.randn(1, 8, 3)
    mask = torch.ones(1, 8, dtype=torch.bool)
    coord_mask = torch.ones(1, 8, dtype=torch.bool)

    with torch.no_grad():
        y_a = no_projection(x=x, coords=coords, mask=mask, coord_mask=coord_mask)
        y_b = with_projection(x=x, coords=coords, mask=mask, coord_mask=coord_mask)
    assert torch.allclose(y_a, y_b, atol=1e-6)

