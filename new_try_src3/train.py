from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
ROOT_STR = str(ROOT)
sys.path = [path for path in sys.path if path != ROOT_STR]
sys.path.insert(0, ROOT_STR)

from new_try_src3.contrast_src import config as cfg  # noqa: E402
from new_try_src3.contrast_src.contrastive_loss import (  # noqa: E402
    RNABindingSupConLoss,
    representation_diagnostics,
    sample_contrastive_residues,
)
from new_try_src3.contrast_src.dataset import RNABindingDataset, pad_collate_fn  # noqa: E402
from new_try_src3.contrast_src.hard_negative_mining import write_hard_negative_statistics  # noqa: E402
from new_try_src3.contrast_src.model import ESM2LGCContrastiveTransformer  # noqa: E402
from src.losses import BinaryFocalLossWithLogits  # noqa: E402
from src.utils.metrics import compute_binary_metrics, find_best_threshold  # noqa: E402


def set_seed(seed: int) -> None:
    """固定 Python、NumPy、PyTorch 随机种子，保证采样可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_train_val(n_samples: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    """没有显式验证集时，才按 baseline 方式从训练集随机切分验证集。"""
    indices = list(range(n_samples))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_size = max(1, int(n_samples * val_ratio))
    return indices[val_size:], indices[:val_size]


def estimate_positive_alpha(dataset: RNABindingDataset) -> tuple[float, float, float, float]:
    """沿用 baseline focal loss 的 alpha 估计，只使用训练集。"""
    pos = 0.0
    total = 0.0
    for i in range(len(dataset)):
        y = dataset[i]["y"]
        pos += float(y.sum().item())
        total += float(y.numel())
    neg = total - pos
    return neg / max(total, 1.0), pos / max(total, 1.0), pos, neg


def build_model(args: argparse.Namespace) -> ESM2LGCContrastiveTransformer:
    """构建 backbone；只有 contrastive_mode != none 时才启用 projection head。"""
    return ESM2LGCContrastiveTransformer(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        dropout=args.dropout,
        sde_dim=args.sde_dim,
        cutoff=args.cutoff,
        k_neighbors=args.k_neighbors,
        use_projection=args.contrastive_mode != "none",
        projection_hidden_dim=args.projection_hidden_dim,
        projection_dim=args.projection_dim,
        projection_dropout=args.projection_dropout,
    )


def forward_batch(
    model: ESM2LGCContrastiveTransformer,
    batch: dict[str, Any],
    device: torch.device,
    return_hidden: bool = False,
):
    """执行原始 ESM2 + LGC + Transformer + classifier forward。"""
    kwargs = {
        "x": batch["x"].to(device, non_blocking=True),
        "coords": batch["coords"].to(device, non_blocking=True),
        "mask": batch["mask"].to(device, non_blocking=True),
        "coord_mask": batch["coord_mask"].to(device, non_blocking=True),
        "return_hidden": return_hidden,
    }
    output = model(**kwargs)
    y = batch["y"].to(device, non_blocking=True)
    mask = kwargs["mask"]
    if return_hidden:
        return output["logits"], output["h"], y, mask
    return output, y, mask


def collect_predictions(
    model: ESM2LGCContrastiveTransformer,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """验证/测试只收集分类概率，不运行 projection、contrastive loss 或 mining。"""
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits, y, mask = forward_batch(model, batch, device, return_hidden=False)
            all_probs.append(torch.sigmoid(logits[mask]).detach().cpu().numpy())
            all_labels.append(y[mask].detach().cpu().numpy())
    return np.concatenate(all_labels, axis=0), np.concatenate(all_probs, axis=0)


def evaluate(
    model: ESM2LGCContrastiveTransformer,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    threshold: float | None = None,
):
    """保持 baseline 的 Val MCC threshold 搜索和测试评估逻辑。"""
    y_true, y_prob = collect_predictions(model, loader, device, amp_enabled)
    if threshold is None:
        threshold, metrics = find_best_threshold(y_true=y_true, y_prob=y_prob, metric_name="mcc")
    else:
        metrics = compute_binary_metrics(y_true=y_true, y_prob=y_prob, threshold=threshold)
    return metrics, threshold


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    """追加 CSV；首次写入时自动写 header。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    """对一个 epoch 内的 contrastive 统计取均值，忽略 NaN。"""
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    out: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row and np.isfinite(float(row[key]))]
        out[key] = float(np.mean(values)) if values else float("nan")
    return out


def compute_contrastive_step(
    model: ESM2LGCContrastiveTransformer,
    h: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    batch: dict[str, Any],
    args: argparse.Namespace,
    generator: torch.Generator,
) -> tuple[torch.Tensor, dict[str, float]]:
    """训练期对比学习分支；none 或 lambda=0 时直接返回 0。"""
    if args.contrastive_mode == "none" or args.contrast_weight == 0.0:
        return h.sum() * 0.0, {
            "positive_sample_count": 0,
            "hard_negative_count": 0,
            "easy_negative_count": 0,
            "positive_positive_similarity": float("nan"),
            "positive_hard_negative_similarity": float("nan"),
            "positive_easy_negative_similarity": float("nan"),
            "delta_hard": float("nan"),
        }

    hard_mask = batch.get("hard_negative_mask")
    easy_mask = batch.get("easy_negative_mask")
    if hard_mask is not None:
        hard_mask = hard_mask.to(h.device, non_blocking=True)
    if easy_mask is not None:
        easy_mask = easy_mask.to(h.device, non_blocking=True)

    sample = sample_contrastive_residues(
        h=h,
        labels=y,
        valid_mask=mask,
        mode=args.contrastive_mode,
        generator=generator,
        max_positive_samples=args.max_positive_samples,
        max_negative_samples=args.max_negative_samples,
        max_contrastive_samples=args.max_contrastive_samples,
        hard_negative_mask=hard_mask,
        easy_negative_mask=easy_mask,
        hard_negative_ratio=args.hard_negative_ratio,
    )
    if sample is None:
        return h.sum() * 0.0, {
            "positive_sample_count": 0,
            "hard_negative_count": 0,
            "easy_negative_count": 0,
            "positive_positive_similarity": float("nan"),
            "positive_hard_negative_similarity": float("nan"),
            "positive_easy_negative_similarity": float("nan"),
            "delta_hard": float("nan"),
        }

    z = model.project(sample.h)
    loss = RNABindingSupConLoss(args.contrast_temperature)(z, sample.labels)
    stats = sample.stats | representation_diagnostics(z, sample.labels, sample.sample_type)
    return loss, stats


def method_name(mode: str) -> str:
    if mode == "none":
        return "ESM2 + LGC + Transformer"
    if mode == "supcon":
        return "ESM2 + LGC + Transformer + RNA-SupCon"
    return "ESM2 + LGC + Transformer + HardNeg-RNA-Contrast"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RNA-binding-specific contrastive representation branch.")
    parser.add_argument("--train-dir", type=Path, default=cfg.TRAIN_DIR)
    parser.add_argument("--val-dir", type=Path, default=cfg.VALID_DIR)
    parser.add_argument("--test-dir", type=Path, default=cfg.TEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=cfg.CACHE_DIR)

    parser.add_argument("--contrastive-mode", choices=["none", "supcon", "hardneg"], default=cfg.CONTRASTIVE_MODE)
    parser.add_argument("--contrast-weight", type=float, default=cfg.CONTRAST_WEIGHT)
    parser.add_argument("--contrast-temperature", type=float, default=cfg.CONTRAST_TEMPERATURE)
    parser.add_argument("--projection-hidden-dim", type=int, default=cfg.PROJECTION_HIDDEN_DIM)
    parser.add_argument("--projection-dim", type=int, default=cfg.PROJECTION_DIM)
    parser.add_argument("--projection-dropout", type=float, default=cfg.PROJECTION_DROPOUT)
    parser.add_argument("--max-positive-samples", type=int, default=cfg.MAX_POSITIVE_SAMPLES)
    parser.add_argument("--max-negative-samples", type=int, default=cfg.MAX_NEGATIVE_SAMPLES)
    parser.add_argument("--max-contrastive-samples", type=int, default=cfg.MAX_CONTRASTIVE_SAMPLES)
    parser.add_argument("--hard-negative-distance", type=float, default=cfg.HARD_NEGATIVE_DISTANCE)
    parser.add_argument("--hard-negative-ratio", type=float, default=cfg.HARD_NEGATIVE_RATIO)

    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--val-ratio", type=float, default=cfg.VAL_RATIO)
    parser.add_argument("--input-dim", type=int, default=cfg.INPUT_DIM)
    parser.add_argument("--hidden-dim", type=int, default=cfg.HIDDEN_DIM)
    parser.add_argument("--num-layers", type=int, default=cfg.NUM_LAYERS)
    parser.add_argument("--num-heads", type=int, default=cfg.NUM_HEADS)
    parser.add_argument("--ffn-dim", type=int, default=cfg.FFN_DIM)
    parser.add_argument("--dropout", type=float, default=cfg.DROPOUT)
    parser.add_argument("--sde-dim", type=int, default=cfg.SDE_DIM)
    parser.add_argument("--cutoff", type=float, default=cfg.CUTOFF)
    parser.add_argument("--k-neighbors", type=int, default=cfg.K_NEIGHBORS)
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    parser.add_argument("--patience", type=int, default=cfg.PATIENCE)
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--accum-steps", type=int, default=cfg.ACCUM_STEPS)
    parser.add_argument("--lr", type=float, default=cfg.LR)
    parser.add_argument("--weight-decay", type=float, default=cfg.WEIGHT_DECAY)
    parser.add_argument("--max-grad-norm", type=float, default=cfg.MAX_GRAD_NORM)
    parser.add_argument("--amp", dest="amp", action="store_true", default=cfg.USE_AMP)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--num-workers", type=int, default=cfg.NUM_WORKERS)
    parser.add_argument("--max-len", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = args.amp and device.type == "cuda"

    with_hard = args.contrastive_mode == "hardneg" and args.contrast_weight > 0
    base_train = RNABindingDataset(args.train_dir, with_hard_negative=False, max_len=args.max_len)
    dataset_kwargs = {
        "max_len": args.max_len,
        "with_hard_negative": False,
        "hard_negative_cache_dir": args.cache_dir,
        "hard_negative_distance": args.hard_negative_distance,
    }

    if args.val_dir is not None:
        train_dataset = RNABindingDataset(
            args.train_dir,
            with_hard_negative=with_hard,
            hard_negative_cache_dir=args.cache_dir,
            hard_negative_distance=args.hard_negative_distance,
            max_len=args.max_len,
        )
        val_dataset = RNABindingDataset(args.val_dir, **dataset_kwargs)
        split_protocol = f"explicit_dirs(train={args.train_dir.resolve()}, val={args.val_dir.resolve()}, test={args.test_dir.resolve()})"
    else:
        train_indices, val_indices = split_train_val(len(base_train), args.val_ratio, args.seed)
        full_train_dataset = RNABindingDataset(
            args.train_dir,
            with_hard_negative=with_hard,
            hard_negative_cache_dir=args.cache_dir,
            hard_negative_distance=args.hard_negative_distance,
            max_len=args.max_len,
        )
        train_dataset = Subset(full_train_dataset, train_indices)
        val_dataset = Subset(RNABindingDataset(args.train_dir, **dataset_kwargs), val_indices)
        split_protocol = f"random_split(seed={args.seed}, val_ratio={args.val_ratio})"
    test_dataset = RNABindingDataset(args.test_dir, **dataset_kwargs)

    alpha, pos_ratio, pos_count, neg_count = estimate_positive_alpha(base_train)
    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": pad_collate_fn,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_args)

    run_name = (
        f"{args.contrastive_mode}_cw{str(args.contrast_weight).replace('.', 'p')}_"
        f"seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    ckpt_path = run_dir / "best_model.pt"
    log_path = run_dir / "training_log.txt"

    config = vars(args) | {
        "method": method_name(args.contrastive_mode),
        "device": str(device),
        "amp_enabled": amp_enabled,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),
        "positive_ratio": pos_ratio,
        "focal_alpha": alpha,
        "split_protocol": split_protocol,
        "original_baseline_files_modified": "NO",
    }
    (run_dir / "config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in config.items()}, indent=2),
        encoding="utf-8",
    )

    print("=" * 80)
    print("RNA-Binding-Specific Contrastive Representation")
    print("=" * 80)
    print(f"METHOD                  : {method_name(args.contrastive_mode)}")
    print(f"CONTRASTIVE_MODE        : {args.contrastive_mode}")
    print(f"CONTRAST_WEIGHT         : {args.contrast_weight}")
    print(f"TRAIN/VAL/TEST samples  : {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")
    print(f"Positive/Negative       : {int(pos_count)}/{int(neg_count)}")
    print(f"RUN_DIR                 : {run_dir}")

    # hard-negative 统计只针对训练集，用于检查 10 Å cutoff 是否过宽或过窄。
    hard_rows: list[dict[str, Any]] = []
    if with_hard:
        source = train_dataset.dataset if isinstance(train_dataset, Subset) else train_dataset
        indices = train_dataset.indices if isinstance(train_dataset, Subset) else range(len(source))
        for index in indices:
            item = source[index]
            stats = item.get("hard_negative_stats")
            if stats:
                hard_rows.append(stats)
        write_hard_negative_statistics(run_dir / "hard_negative_statistics.csv", hard_rows)

    with log_path.open("w", encoding="utf-8") as log:
        log.write(json.dumps(config, indent=2, default=str) + "\n")

    model = build_model(args).to(device)
    criterion = BinaryFocalLossWithLogits(alpha=alpha, gamma=2.0, reduction="mean")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=amp_enabled)

    best_val_mcc = -1e9
    best_epoch = -1
    best_threshold = 0.5
    bad_epochs = 0
    repr_fields = [
        "epoch",
        "positive_sample_count",
        "hard_negative_count",
        "easy_negative_count",
        "positive_positive_similarity",
        "positive_hard_negative_similarity",
        "positive_easy_negative_similarity",
        "delta_hard",
    ]

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_cls_loss = 0.0
        total_contrast_loss = 0.0
        total_steps = 0
        epoch_repr_rows: list[dict[str, float]] = []
        optimizer.zero_grad(set_to_none=True)
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed + epoch * 1000003)

        for step, batch in enumerate(train_loader, start=1):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits, h, y, mask = forward_batch(model, batch, device, return_hidden=True)
                valid_logits = logits[mask]
                valid_y = y[mask]
                loss_cls = criterion(valid_logits, valid_y)
                loss_contrast, repr_stats = compute_contrastive_step(model, h, y, mask, batch, args, generator)
                loss = (loss_cls + args.contrast_weight * loss_contrast) / args.accum_steps

            scaler.scale(loss).backward()
            if step % args.accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float((loss.detach() * args.accum_steps).cpu().item())
            total_cls_loss += float(loss_cls.detach().cpu().item())
            total_contrast_loss += float(loss_contrast.detach().cpu().item())
            total_steps += 1
            epoch_repr_rows.append(repr_stats)

        avg_loss = total_loss / max(total_steps, 1)
        avg_cls = total_cls_loss / max(total_steps, 1)
        avg_contrast = total_contrast_loss / max(total_steps, 1)
        val_metrics, val_threshold = evaluate(model, val_loader, device, amp_enabled, threshold=None)
        improved = val_metrics["mcc"] > best_val_mcc
        if improved:
            best_val_mcc = val_metrics["mcc"]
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
                    "config": config,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1

        repr_mean = mean_dict(epoch_repr_rows)
        repr_row = {"epoch": epoch} | repr_mean
        append_csv(run_dir / "representation_stats.csv", repr_row, repr_fields)
        line = (
            f"Epoch {epoch:03d} | train_total_loss={avg_loss:.6f} | train_cls_loss={avg_cls:.6f} | "
            f"train_contrast_loss={avg_contrast:.6f} | val_mcc={val_metrics['mcc']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | val_aupr={val_metrics['aupr']:.4f} | "
            f"thr={val_threshold:.2f} | pos={repr_mean.get('positive_sample_count', 0):.1f} | "
            f"hard={repr_mean.get('hard_negative_count', 0):.1f} | easy={repr_mean.get('easy_negative_count', 0):.1f} | "
            f"{'BEST' if improved else ''}"
        )
        print(line)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(line + "\n")

        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, _ = evaluate(model, test_loader, device, amp_enabled, threshold=best_threshold)

    result = {
        "method": method_name(args.contrastive_mode),
        "contrastive_mode": args.contrastive_mode,
        "contrast_weight": args.contrast_weight,
        "hard_negative_distance": args.hard_negative_distance if args.contrastive_mode == "hardneg" else "",
        "val_mcc": best_val_mcc,
        "test_mcc": test_metrics["mcc"],
        "test_auc": test_metrics["auc"],
        "test_aupr": test_metrics["aupr"],
        "test_f1": test_metrics["f1"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_specificity": test_metrics["specificity"],
        "best_threshold": best_threshold,
        "best_epoch": best_epoch,
        "seed": args.seed,
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt_path),
    }
    metric_fields = list(result.keys())
    append_csv(run_dir / "metrics.csv", result, metric_fields)
    append_csv(args.output_dir / "metrics.csv", result, metric_fields)
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("=" * 80)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

