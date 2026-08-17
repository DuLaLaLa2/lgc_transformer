from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.rna_dataset import RNABindingDataset, pad_collate_fn
from src.models.rna_3d_srpe import RNA3DSRPEModel


PROJECT_DIR = Path("/root/myproject_3D-SRPE")
TRAIN_DIR = PROJECT_DIR / "features" / "merged" / "RNA-495_Train"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 1

INPUT_DIM = 2560
HIDDEN_DIM = 512
SDE_DIM = 16

# Smoke test 先用 2 层，确认没问题后训练再改 4 或 8。
NUM_LAYERS = 2
NUM_HEADS = 8
FFN_DIM = 2048

# 可选: "bias" 或 "kv" "sparse_kv"
ATTENTION_TYPE = "sparse_kv"
SPARSE_K = 32
# 如果 CUDA OOM，把 128 改成 64 或 32。
QUERY_CHUNK_SIZE = 128


def find_short_sample_batch(dataset, max_len=512):
    for i in range(len(dataset)):
        item = dataset[i]
        if item["length"] <= max_len:
            return pad_collate_fn([item])

    return pad_collate_fn([dataset[0]])


def find_longest_sample_batch(dataset):
    max_len = -1
    max_idx = -1

    for i in range(len(dataset)):
        item = dataset[i]
        if item["length"] > max_len:
            max_len = item["length"]
            max_idx = i

    return pad_collate_fn([dataset[max_idx]])


def run_one_batch(batch, model, title):
    print("=" * 80)
    print(title)
    print("=" * 80)

    x = batch["x"].to(DEVICE)
    coords = batch["coords"].to(DEVICE)
    mask = batch["mask"].to(DEVICE)
    coord_mask = batch["coord_mask"].to(DEVICE)

    print("ids        :", batch["ids"])
    print("lengths    :", batch["lengths"].tolist())
    print("x shape    :", x.shape)
    print("coords     :", coords.shape)

    model.eval()

    with torch.no_grad():
        outputs = model(
            x=x,
            coords=coords,
            mask=mask,
            coord_mask=coord_mask,
            return_aux=True,
        )

    logits = outputs["logits"]
    dist = outputs["dist"]
    sde = outputs["sde"]
    h = outputs["h"]

    print("logits shape:", logits.shape)
    print("dist shape  :", dist.shape)
    print("sde shape   :", sde.shape)
    print("h shape     :", h.shape)

    print("logits NaN  :", torch.isnan(logits).any().item())
    print("h NaN       :", torch.isnan(h).any().item())
    print("sde NaN     :", torch.isnan(sde).any().item())

    valid_logits = logits[mask]
    print("valid logits min/max:", valid_logits.min().item(), valid_logits.max().item())

    padding_mask = ~mask
    if padding_mask.any():
        padding_max = logits[padding_mask].abs().max().item()
    else:
        padding_max = 0.0

    print("padding logits max:", padding_max)

    assert logits.shape == mask.shape
    assert not torch.isnan(logits).any().item()
    assert not torch.isnan(h).any().item()
    assert not torch.isnan(sde).any().item()

    print("Forward check passed.")


def main():
    print(f"Using device: {DEVICE}")
    print(f"ATTENTION_TYPE: {ATTENTION_TYPE}")

    dataset = RNABindingDataset(TRAIN_DIR)

    model = RNA3DSRPEModel(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        ffn_dim=FFN_DIM,
        dropout=0.1,
        sde_dim=SDE_DIM,
        cutoff=30.0,
        use_lgc=True,
        k_neighbors=16,
        attention_type=ATTENTION_TYPE,
        query_chunk_size=QUERY_CHUNK_SIZE,
        modulate_key=True,
        modulate_value=True,
        sparse_k_neighbors=SPARSE_K,
    ).to(DEVICE)

    short_batch = find_short_sample_batch(dataset, max_len=512)
    run_one_batch(short_batch, model, "Short sample forward test")

    longest_batch = find_longest_sample_batch(dataset)
    run_one_batch(longest_batch, model, "Longest sample forward test")

    print("Stage 5 Spatial Transformer test finished successfully.")


if __name__ == "__main__":
    main()