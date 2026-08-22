from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from new_try_src2.lappe_src.laplacian_pe import (  # noqa: E402
    LaplacianStructuralPE,
    build_knn_adjacency,
    compute_raw_laplacian_pe,
)


def test_shape_and_raw_shape():
    coords = torch.randn(100, 3)
    module = LaplacianStructuralPE(k_eigenvectors=16, d_model=256, graph_k=16)
    out = module(ca_coords=coords, valid_mask=torch.ones(100, dtype=torch.bool))
    raw = compute_raw_laplacian_pe(coords, k_eigenvectors=16, graph_k=16)
    assert out.shape == (100, 256)
    assert raw["eigenvectors"].shape == (100, 16)


def test_rotation_invariant_adjacency():
    coords = torch.randn(64, 3)
    theta = torch.tensor(0.7)
    rotation = torch.tensor(
        [
            [torch.cos(theta), -torch.sin(theta), 0.0],
            [torch.sin(theta), torch.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    adj = build_knn_adjacency(coords, graph_k=8)
    adj_rot = build_knn_adjacency(coords @ rotation, graph_k=8)
    assert torch.equal(adj, adj_rot)


def test_translation_invariant_spectrum_and_sorted_values():
    coords = torch.randn(50, 3)
    shifted = coords + torch.tensor([10.0, -3.0, 2.0])
    raw = compute_raw_laplacian_pe(coords, k_eigenvectors=8, graph_k=8)
    shifted_raw = compute_raw_laplacian_pe(shifted, k_eigenvectors=8, graph_k=8)
    eig = raw["eigenvalues"]
    assert torch.all(eig[:-1] <= eig[1:] + 1e-6)
    assert torch.allclose(eig, shifted_raw["eigenvalues"], atol=1e-5)


def test_sign_flip_is_columnwise():
    raw = torch.randn(2, 10, 4)
    mask = torch.ones(2, 4, dtype=torch.bool)
    module = LaplacianStructuralPE(k_eigenvectors=4, d_model=16, graph_k=3, sign_flip=True)
    module.train()
    flipped = module._apply_sign_flip(raw, eig_mask=mask)
    ratio = flipped / raw
    for b in range(raw.shape[0]):
        for k in range(raw.shape[-1]):
            assert torch.allclose(ratio[b, :, k], ratio[b, :1, k])
            assert ratio[b, 0, k].item() in (-1.0, 1.0)
