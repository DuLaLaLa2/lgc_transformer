from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.rna_dataset import RNABindingDataset, pad_collate_fn
from src.models.sde import SpatialDistanceEncoder


PROJECT_DIR = Path("/root/autodl-tmp/myproject_3D-SRPE")
TRAIN_DIR = PROJECT_DIR / "features" / "merged" / "RNA-495_Train"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 2
NUM_BASIS = 16
CUTOFF = 30.0


def check_sde_outputs(outputs):
    dist = outputs["dist"]
    pair_mask = outputs["pair_mask"]
    sde = outputs["sde"]
    sde_mask = outputs["sde_mask"]

    print("-" * 80)
    print("dist shape     :", dist.shape)
    print("pair_mask shape:", pair_mask.shape)
    print("sde shape      :", sde.shape)
    print("sde_mask shape :", sde_mask.shape)

    print("dist dtype     :", dist.dtype)
    print("sde dtype      :", sde.dtype)
    print("dist device    :", dist.device)
    print("sde device     :", sde.device)

    print("dist min/max   :", dist.min().item(), dist.max().item())
    print("sde min/max    :", sde.min().item(), sde.max().item())

    print("pair_mask count:", pair_mask.sum().item())
    print("sde_mask count :", sde_mask.sum().item())

    has_nan_dist = torch.isnan(dist).any().item()
    has_nan_sde = torch.isnan(sde).any().item()

    print("dist has NaN   :", has_nan_dist)
    print("sde has NaN    :", has_nan_sde)

    # Symmetry check
    sym_error = (dist - dist.transpose(1, 2)).abs().max().item()
    print("dist symmetry max error:", sym_error)

    # Diagonal check
    diag = torch.diagonal(dist, dim1=1, dim2=2)
    diag_max = diag.abs().max().item()
    print("dist diagonal max:", diag_max)

    # SDE should be zero where sde_mask is False
    invalid_sde_max = sde[~sde_mask].abs().max().item() if (~sde_mask).any() else 0.0
    print("invalid sde max:", invalid_sde_max)

    assert not has_nan_dist, "dist contains NaN"
    assert not has_nan_sde, "sde contains NaN"
    assert sym_error < 1e-4, f"dist is not symmetric, error={sym_error}"
    assert diag_max < 1e-4, f"dist diagonal is not zero, max={diag_max}"
    assert invalid_sde_max < 1e-5, f"SDE outside mask is not zero, max={invalid_sde_max}"

    print("SDE output check passed.")
    print("-" * 80)


def test_first_batch():
    print("=" * 80)
    print("Test Stage 3 SDE on first batch")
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

    coords = batch["coords"].to(DEVICE)
    mask = batch["mask"].to(DEVICE)
    coord_mask = batch["coord_mask"].to(DEVICE)

    encoder = SpatialDistanceEncoder(
        num_basis=NUM_BASIS,
        cutoff=CUTOFF,
    ).to(DEVICE)

    with torch.no_grad():
        outputs = encoder(
            coords=coords,
            mask=mask,
            coord_mask=coord_mask,
        )

    print("Batch ids:", batch["ids"])
    print("Lengths  :", batch["lengths"].tolist())

    check_sde_outputs(outputs)


def test_longest_sample():
    print("=" * 80)
    print("Test Stage 3 SDE on longest sample")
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

    coords = batch["coords"].to(DEVICE)
    mask = batch["mask"].to(DEVICE)
    coord_mask = batch["coord_mask"].to(DEVICE)

    encoder = SpatialDistanceEncoder(
        num_basis=NUM_BASIS,
        cutoff=CUTOFF,
    ).to(DEVICE)

    with torch.no_grad():
        outputs = encoder(
            coords=coords,
            mask=mask,
            coord_mask=coord_mask,
        )

    print("Sample id:", batch["ids"][0])
    print("Length   :", batch["lengths"].item())

    check_sde_outputs(outputs)


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")

    test_first_batch()
    test_longest_sample()

    print("Stage 3 SDE test finished successfully.")