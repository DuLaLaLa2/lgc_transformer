import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from src.data.rna_dataset import RNABindingDataset, pad_collate_fn
from src.models.baseline_models import ESM2MLPBaseline, ESM2TransformerBaseline
from src.losses import BinaryFocalLossWithLogits
from src.utils.metrics import compute_binary_metrics, find_best_threshold
from src.models.lgc_transformer_model import ESM2LGCTransformer


# =========================================================
# Basic config
# =========================================================
PROJECT_DIR = Path("/myproj")
#   "RNA-432-RNAdetector_Train"
#   "RNA-210-RNAdetector_Valid"
TRAIN_DIR = PROJECT_DIR / "features" / "merged" / "RNA_Train"
VAL_DIR = PROJECT_DIR / "features" / "merged" / "RNA_Valid"
TEST_DIR = PROJECT_DIR / "features" / "merged" / "RNA-161_Test"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "checkpoints"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Choose: "mlp", "transformer", or "lgc_transformer"
MODEL_TYPE = "lgc_transformer"

SEED = 42

INPUT_DIM = 2560
HIDDEN_DIM = 512

NUM_LAYERS = 4
NUM_HEADS = 8
FFN_DIM = 2048
DROPOUT = 0.1
USE_SEQ_POS = False

EPOCHS = 80
PATIENCE = 15

# If CUDA OOM, set BATCH_SIZE = 1 and increase ACCUM_STEPS.
BATCH_SIZE = 2
ACCUM_STEPS = 4

LR = 1e-4
WEIGHT_DECAY = 1e-2
MAX_GRAD_NORM = 1.0

USE_AMP = True
NUM_WORKERS = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# Utils
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def estimate_positive_alpha(dataset):
    """
    Estimate positive-class alpha for focal loss.

    alpha = num_negative / total
    If positives are rare, alpha will be large.
    """
    pos = 0.0
    total = 0.0

    for i in range(len(dataset)):
        item = dataset[i]
        y = item["y"]
        pos += float(y.sum().item())
        total += float(y.numel())

    neg = total - pos

    pos_ratio = pos / max(total, 1.0)
    alpha = neg / max(total, 1.0)

    return alpha, pos_ratio, pos, neg


def build_model():
    if MODEL_TYPE == "mlp":
        model = ESM2MLPBaseline(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            dropout=DROPOUT,
        )
    elif MODEL_TYPE == "transformer":
        model = ESM2TransformerBaseline(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            num_heads=NUM_HEADS,
            ffn_dim=FFN_DIM,
            dropout=DROPOUT,
            use_seq_pos=USE_SEQ_POS,
        )
    elif MODEL_TYPE == "lgc_transformer":
        model = ESM2LGCTransformer(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            num_heads=NUM_HEADS,
            ffn_dim=FFN_DIM,
            dropout=DROPOUT,
            sde_dim=16,
            cutoff=30.0,
            k_neighbors=16,
        )
    else:
        raise ValueError(f"Unknown MODEL_TYPE: {MODEL_TYPE}")

    return model


def forward_batch(model, batch):
    x = batch["x"].to(DEVICE, non_blocking=True)
    y = batch["y"].to(DEVICE, non_blocking=True)
    mask = batch["mask"].to(DEVICE, non_blocking=True)

    if MODEL_TYPE == "lgc_transformer":
        coords = batch["coords"].to(DEVICE, non_blocking=True)
        coord_mask = batch["coord_mask"].to(DEVICE, non_blocking=True)

        logits = model(
            x=x,
            coords=coords,
            mask=mask,
            coord_mask=coord_mask,
        )
    else:
        logits = model(x, mask=mask)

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


# =========================================================
# Main
# =========================================================
def main():
    set_seed(SEED)

    print("=" * 80)
    print("Stage 2 Baseline Training")
    print("=" * 80)
    print(f"PROJECT_DIR: {PROJECT_DIR}")
    print(f"TRAIN_DIR  : {TRAIN_DIR}")
    print(f"VAL_DIR    : {VAL_DIR}")
    print(f"TEST_DIR   : {TEST_DIR}")
    print(f"MODEL_TYPE : {MODEL_TYPE}")
    print(f"DEVICE     : {DEVICE}")
    print("=" * 80)

    # Directly use the predefined train/validation/test sets.
    train_dataset = RNABindingDataset(TRAIN_DIR)
    val_dataset = RNABindingDataset(VAL_DIR)
    test_dataset = RNABindingDataset(TEST_DIR)

    print(f"Train samples     : {len(train_dataset)}")
    print(f"Val samples       : {len(val_dataset)}")
    print(f"Test samples      : {len(test_dataset)}")

    # Estimate class imbalance using only the training set.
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
        pin_memory=True,
        collate_fn=pad_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=pad_collate_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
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

    ckpt_name = f"stage2_{MODEL_TYPE}_best_1077_135_161.pt"
    ckpt_path = OUTPUT_DIR / ckpt_name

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
                        "model_type": MODEL_TYPE,
                        "input_dim": INPUT_DIM,
                        "hidden_dim": HIDDEN_DIM,
                        "num_layers": NUM_LAYERS,
                        "num_heads": NUM_HEADS,
                        "ffn_dim": FFN_DIM,
                        "dropout": DROPOUT,
                        "use_seq_pos": USE_SEQ_POS,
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
    print(f"Best val MCC      : {best_val_mcc:.4f}")
    print(f"Best epoch        : {best_epoch}")
    print(f"Best threshold    : {best_threshold:.2f}")
    print(f"Best checkpoint   : {ckpt_path}")
    print("=" * 80)

    print("Loading best checkpoint for test evaluation...")
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics, _ = evaluate(
        model=model,
        loader=test_loader,
        threshold=best_threshold,
    )

    print("=" * 80)
    print("Independent Test Results on RNA-161_Test")
    print("=" * 80)

    for k, v in test_metrics.items():
        if isinstance(v, float):
            print(f"{k:12s}: {v:.6f}")
        else:
            print(f"{k:12s}: {v}")

    print("=" * 80)


if __name__ == "__main__":
    main()