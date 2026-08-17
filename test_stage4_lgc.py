from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.rna_dataset import RNABindingDataset, pad_collate_fn
from src.models.sde import SpatialDistanceEncoder
from src.models.lgc import LocalGeometricContext


PROJECT_DIR = Path("/root/autodl-tmp/myproject_3D-SRPE")
TRAIN_DIR = PROJECT_DIR / "features" / "merged" / "RNA-495_Train"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 2
INPUT_DIM = 2560
HIDDEN_DIM = 512
SDE_DIM = 16
K_NEIGHBORS = 16
CUTOFF = 30.0


def build_input_projector():
    return nn.Sequential(
        nn.Linear(INPUT_DIM, HIDDEN_DIM),
        nn.LayerNorm(HIDDEN_DIM),
        nn.GELU(),
        nn.Dropout(0.1),
    )


def check_lgc_outputs(outputs, mask):
    h_lgc = outputs["h"]
    g = outputs["g"]
    knn_idx = outputs["knn_idx"]
    knn_mask = outputs["knn_mask"]

    print("-" * 80)
    print("h_lgc shape   :", h_lgc.shape)
    print("g shape       :", g.shape)
    print("knn_idx shape :", knn_idx.shape)
    print("knn_mask shape:", knn_mask.shape)

    print("h_lgc dtype   :", h_lgc.dtype)
    print("h_lgc device  :", h_lgc.device)

    print("h_lgc min/max :", h_lgc.min().item(), h_lgc.max().item())
    print("g min/max     :", g.min().item(), g.max().item())

    print("h_lgc has NaN :", torch.isnan(h_lgc).any().item())
    print("g has NaN     :", torch.isnan(g).any().item())

    valid_neighbor_counts = knn_mask.sum(dim=-1)  # [B, L]

    real_counts = valid_neighbor_counts[mask]

    print("valid neighbor count min :", real_counts.min().item())
    print("valid neighbor count max :", real_counts.max().item())
    print("valid neighbor count mean:", real_counts.float().mean().item())

    # Padding positions should be zero after LGC.
    padding_mask = ~mask
    if padding_mask.any():
        padding_max = h_lgc[padding_mask].abs().max().item()
    else:
        padding_max = 0.0

    print("padding h_lgc max:", padding_max)

    assert not torch.isnan(h_lgc).any().item(), "h_lgc contains NaN"
    assert not torch.isnan(g).any().item(), "g contains NaN"
    assert padding_max < 1e-5, f"padding positions are not zero: {padding_max}"

    print("LGC output check passed.")
    print("-" * 80)


def test_first_batch():
    print("=" * 80)
    print("Test Stage 4 LGC on first batch")
    print("=" * 80)

    dataset = RNABindingDataset(TRAIN_DIR)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        collate_fn=pad_collate_fn,
    )

    batch = next(iter(loader))

    x = batch["x"].to(DEVICE)
    coords = batch["coords"].to(DEVICE)
    mask = batch["mask"].to(DEVICE)
    coord_mask = batch["coord_mask"].to(DEVICE)

    input_proj = build_input_projector().to(DEVICE)
    spatial_encoder = SpatialDistanceEncoder(
        num_basis=SDE_DIM,
        cutoff=CUTOFF,
    ).to(DEVICE)

    lgc = LocalGeometricContext(
        hidden_dim=HIDDEN_DIM,
        sde_dim=SDE_DIM,
        k_neighbors=K_NEIGHBORS,
        dropout=0.1,
    ).to(DEVICE)

    input_proj.eval()
    spatial_encoder.eval()
    lgc.eval()

    with torch.no_grad():
        h = input_proj(x)
        h = h * mask.unsqueeze(-1).to(h.dtype)

        spatial_outputs = spatial_encoder(
            coords=coords,
            mask=mask,
            coord_mask=coord_mask,
        )

        outputs = lgc(
            h=h,
            dist=spatial_outputs["dist"],
            sde=spatial_outputs["sde"],
            mask=mask,
            sde_mask=spatial_outputs["sde_mask"],
            return_knn=True,
        )

    print("Batch ids:", batch["ids"])
    print("Lengths  :", batch["lengths"].tolist())

    print("Input h shape:", h.shape)
    print("dist shape   :", spatial_outputs["dist"].shape)
    print("sde shape    :", spatial_outputs["sde"].shape)

    check_lgc_outputs(outputs, mask)


def test_longest_sample():
    print("=" * 80)
    print("Test Stage 4 LGC on longest sample")
    print("=" * 80)

    dataset = RNABindingDataset(TRAIN_DIR)

    max_len = -1
    max_idx = -1

    for i in range(len(dataset)):
        item = dataset[i]
        if item["length"] > max_len:
            max_len = item["length"]
            max_idx = i

    print(f"Longest sample index : {max_idx}")
    print(f"Longest sample length: {max_len}")

    item = dataset[max_idx]
    batch = pad_collate_fn([item])

    x = batch["x"].to(DEVICE)
    coords = batch["coords"].to(DEVICE)
    mask = batch["mask"].to(DEVICE)
    coord_mask = batch["coord_mask"].to(DEVICE)

    input_proj = build_input_projector().to(DEVICE)
    spatial_encoder = SpatialDistanceEncoder(
        num_basis=SDE_DIM,
        cutoff=CUTOFF,
    ).to(DEVICE)

    lgc = LocalGeometricContext(
        hidden_dim=HIDDEN_DIM,
        sde_dim=SDE_DIM,
        k_neighbors=K_NEIGHBORS,
        dropout=0.1,
    ).to(DEVICE)

    input_proj.eval()
    spatial_encoder.eval()
    lgc.eval()

    with torch.no_grad():
        h = input_proj(x)
        h = h * mask.unsqueeze(-1).to(h.dtype)

        spatial_outputs = spatial_encoder(
            coords=coords,
            mask=mask,
            coord_mask=coord_mask,
        )

        outputs = lgc(
            h=h,
            dist=spatial_outputs["dist"],
            sde=spatial_outputs["sde"],
            mask=mask,
            sde_mask=spatial_outputs["sde_mask"],
            return_knn=True,
        )

    print("Sample id:", batch["ids"][0])
    print("Length   :", batch["lengths"].item())

    print("Input h shape:", h.shape)
    print("dist shape   :", spatial_outputs["dist"].shape)
    print("sde shape    :", spatial_outputs["sde"].shape)

    check_lgc_outputs(outputs, mask)


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")

    test_first_batch()
    test_longest_sample()

    print("Stage 4 LGC test finished successfully.")