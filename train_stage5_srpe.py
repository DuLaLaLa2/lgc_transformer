import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from src.data.rna_dataset import RNABindingDataset, pad_collate_fn
from src.models.rna_3d_srpe import RNA3DSRPEModel
from src.losses import BinaryFocalLossWithLogits
from src.utils.metrics import compute_binary_metrics, find_best_threshold


# =========================================================
# Config
# =========================================================
PROJECT_DIR = Path("/myproj")

TRAIN_DIR = PROJECT_DIR / "features" / "merged" / "RNA_Train"
VAL_DIR = PROJECT_DIR / "features" / "merged" / "RNA_Valid"
TEST_DIR = PROJECT_DIR / "features" / "merged" / "RNA_Test"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "checkpoints"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

INPUT_DIM = 2560
HIDDEN_DIM = 256
SDE_DIM = 16

NUM_LAYERS = 4
NUM_HEADS = 8
FFN_DIM = 2048
DROPOUT = 0.1

USE_LGC = True
K_NEIGHBORS = 16
CUTOFF = 30.0

# Choose: "bias", "kv", or "sparse_kv"
ATTENTION_TYPE = "kv"

SPARSE_K = 32
QUERY_CHUNK_SIZE = 32

# Full KV: True / True
# Key-only: True / False
# Value-only: False / True
MODULATE_KEY = True
MODULATE_VALUE = False

EPOCHS = 100
PATIENCE = 10

BATCH_SIZE = 1
ACCUM_STEPS = 4

LR = 1e-4
WEIGHT_DECAY = 1e-2
MAX_GRAD_NORM = 1.0

USE_AMP = False
NUM_WORKERS = 2

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE = torch.device("cpu")

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def estimate_positive_alpha(dataset):
    pos = 0.0
    total = 0.0

    for i in range(len(dataset)):
        item = dataset[i]
        y = item["y"]
        pos += float(y.sum().item())
        total += float(y.numel())

    neg = total - pos
    pos_ratio = pos / max(total, 1.0)

    # Fewer positive samples result in a larger alpha.
    alpha = neg / max(total, 1.0)

    return alpha, pos_ratio, pos, neg


def build_model():
    model = RNA3DSRPEModel(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        ffn_dim=FFN_DIM,
        dropout=DROPOUT,
        sde_dim=SDE_DIM,
        cutoff=CUTOFF,
        use_lgc=USE_LGC,
        k_neighbors=K_NEIGHBORS,
        attention_type=ATTENTION_TYPE,
        query_chunk_size=QUERY_CHUNK_SIZE,
        sparse_k_neighbors=SPARSE_K,
        modulate_key=MODULATE_KEY,
        modulate_value=MODULATE_VALUE,
    )

    return model


def forward_batch(model, batch):
    x = batch["x"].to(DEVICE, non_blocking=True)
    coords = batch["coords"].to(DEVICE, non_blocking=True)
    y = batch["y"].to(DEVICE, non_blocking=True)
    mask = batch["mask"].to(DEVICE, non_blocking=True)
    coord_mask = batch["coord_mask"].to(DEVICE, non_blocking=True)

    logits = model(
        x=x,
        coords=coords,
        mask=mask,
        coord_mask=coord_mask,
    )

    return logits, y, mask


def collect_predictions(model, loader):
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            with autocast(enabled=USE_AMP):
                logits, y, mask = forward_batch(model, batch)

            valid_logits = logits[mask]
            valid_y = y[mask]

            probs = torch.sigmoid(valid_logits)

            all_probs.append(probs.detach().cpu().numpy())
            all_labels.append(valid_y.detach().cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    return all_labels, all_probs


def evaluate(model, loader, threshold=None):
    y_true, y_prob = collect_predictions(model, loader)

    if threshold is None:
        threshold, metrics = find_best_threshold(
            y_true=y_true,
            y_prob=y_prob,
            metric_name="mcc",
        )
    else:
        metrics = compute_binary_metrics(
            y_true=y_true,
            y_prob=y_prob,
            threshold=threshold,
        )

    return metrics, threshold


def main():
    set_seed(SEED)

    print("=" * 80)
    print("Stage 5 RNA-3D-SRPE Training")
    print("=" * 80)
    print(f"TRAIN_DIR       : {TRAIN_DIR}")
    print(f"VAL_DIR         : {VAL_DIR}")
    print(f"TEST_DIR        : {TEST_DIR}")
    print(f"DEVICE          : {DEVICE}")
    print(f"ATTENTION_TYPE  : {ATTENTION_TYPE}")
    print(f"USE_LGC         : {USE_LGC}")
    print(f"NUM_LAYERS      : {NUM_LAYERS}")
    print(f"QUERY_CHUNK_SIZE: {QUERY_CHUNK_SIZE}")
    print(f"SPARSE_K        : {SPARSE_K}")
    print(f"MODULATE_KEY    : {MODULATE_KEY}")
    print(f"MODULATE_VALUE  : {MODULATE_VALUE}")
    print("=" * 80)

    # Directly load the predefined train, validation, and test sets.
    train_dataset = RNABindingDataset(TRAIN_DIR)
    val_dataset = RNABindingDataset(VAL_DIR)
    test_dataset = RNABindingDataset(TEST_DIR)

    print(f"Train samples     : {len(train_dataset)}")
    print(f"Val samples       : {len(val_dataset)}")
    print(f"Test samples      : {len(test_dataset)}")

    # Estimate class imbalance using only the predefined training set.
    alpha, pos_ratio, pos_count, neg_count = estimate_positive_alpha(train_dataset)

    print("-" * 80)
    print(f"Positive residues : {int(pos_count)}")
    print(f"Negative residues : {int(neg_count)}")
    print(f"Positive ratio    : {pos_ratio:.6f}")
    print(f"Focal alpha(pos)  : {alpha:.6f}")
    print("-" * 80)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        collate_fn=pad_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        collate_fn=pad_collate_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        collate_fn=pad_collate_fn,
    )

    model = build_model().to(DEVICE)

    criterion = BinaryFocalLossWithLogits(
        alpha=alpha,
        gamma=2.0,
        reduction="mean",
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scaler = GradScaler(enabled=USE_AMP)

    best_val_mcc = -1e9
    best_epoch = -1
    best_threshold = 0.5
    bad_epochs = 0

    tag = f"stage5_{ATTENTION_TYPE}"
    if USE_LGC:
        tag += "_lgc"
    else:
        tag += "_nolgc"

    if ATTENTION_TYPE == "kv":
        if MODULATE_KEY and MODULATE_VALUE:
            tag += "_kv"
        elif MODULATE_KEY and not MODULATE_VALUE:
            tag += "_konly"
        elif MODULATE_VALUE and not MODULATE_KEY:
            tag += "_vonly"

    if ATTENTION_TYPE == "sparse_kv":
        tag += f"_k{SPARSE_K}"

    ckpt_path = OUTPUT_DIR / f"{tag}_best.pt"

    print("Start training...")
    print("=" * 80)

    for epoch in range(1, EPOCHS + 1):
        model.train()

        total_loss = 0.0
        total_steps = 0

        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            with autocast(enabled=USE_AMP):
                logits, y, mask = forward_batch(model, batch)

                valid_logits = logits[mask]
                valid_y = y[mask]

                loss = criterion(valid_logits, valid_y)
                loss = loss / ACCUM_STEPS

            scaler.scale(loss).backward()

            if step % ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item() * ACCUM_STEPS
            total_steps += 1

        avg_train_loss = total_loss / max(total_steps, 1)

        val_metrics, val_threshold = evaluate(
            model=model,
            loader=val_loader,
            threshold=None,
        )

        val_mcc = val_metrics["mcc"]
        improved = val_mcc > best_val_mcc

        if improved:
            best_val_mcc = val_mcc
            best_epoch = epoch
            best_threshold = val_threshold
            bad_epochs = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_mcc": best_val_mcc,
                    "best_threshold": best_threshold,
                    "config": {
                        "input_dim": INPUT_DIM,
                        "hidden_dim": HIDDEN_DIM,
                        "num_layers": NUM_LAYERS,
                        "num_heads": NUM_HEADS,
                        "ffn_dim": FFN_DIM,
                        "dropout": DROPOUT,
                        "sde_dim": SDE_DIM,
                        "cutoff": CUTOFF,
                        "use_lgc": USE_LGC,
                        "k_neighbors": K_NEIGHBORS,
                        "attention_type": ATTENTION_TYPE,
                        "query_chunk_size": QUERY_CHUNK_SIZE,
                        "modulate_key": MODULATE_KEY,
                        "modulate_value": MODULATE_VALUE,
                        "batch_size": BATCH_SIZE,
                        "accum_steps": ACCUM_STEPS,
                        "lr": LR,
                        "weight_decay": WEIGHT_DECAY,
                        "focal_alpha": alpha,
                    },
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1

        print(
            f"Epoch {epoch:03d} | "
            f"loss={avg_train_loss:.6f} | "
            f"val_mcc={val_metrics['mcc']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | "
            f"val_aupr={val_metrics['aupr']:.4f} | "
            f"val_precision={val_metrics['precision']:.4f} | "
            f"val_recall={val_metrics['recall']:.4f} | "
            f"thr={val_threshold:.2f} | "
            f"{'BEST' if improved else ''}"
        )

        if bad_epochs >= PATIENCE:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    print("=" * 80)
    print("Training finished.")
    print(f"Best val MCC    : {best_val_mcc:.4f}")
    print(f"Best epoch      : {best_epoch}")
    print(f"Best threshold  : {best_threshold:.2f}")
    print(f"Best checkpoint : {ckpt_path}")
    print("=" * 80)

    print("Loading best checkpoint for independent test...")
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics, _ = evaluate(
        model=model,
        loader=test_loader,
        threshold=best_threshold,
    )

    print("=" * 80)
    print("Independent Test Results on RNA_Test")
    print("=" * 80)

    for k, v in test_metrics.items():
        if isinstance(v, float):
            print(f"{k:12s}: {v:.6f}")
        else:
            print(f"{k:12s}: {v}")

    print("=" * 80)


if __name__ == "__main__":
    main()