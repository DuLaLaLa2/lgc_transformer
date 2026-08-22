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

from new_try_src2.lappe_src.dataset import RNABindingDataset, pad_collate_fn  # noqa: E402
from new_try_src2.lappe_src.model import ESM2LGCLapPETransformer  # noqa: E402
from src.losses import BinaryFocalLossWithLogits  # noqa: E402
from src.utils.metrics import compute_binary_metrics, find_best_threshold  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_train_val(n_samples: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    indices = list(range(n_samples))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_size = max(1, int(n_samples * val_ratio))
    return indices[val_size:], indices[:val_size]


def estimate_positive_alpha(dataset: RNABindingDataset) -> tuple[float, float, float, float]:
    pos = 0.0
    total = 0.0
    for i in range(len(dataset)):
        y = dataset[i]["y"]
        pos += float(y.sum().item())
        total += float(y.numel())
    neg = total - pos
    return neg / max(total, 1.0), pos / max(total, 1.0), pos, neg


def build_model(args: argparse.Namespace) -> ESM2LGCLapPETransformer:
    return ESM2LGCLapPETransformer(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        dropout=args.dropout,
        sde_dim=args.sde_dim,
        cutoff=args.cutoff,
        k_neighbors=args.k_neighbors,
        use_lap_pe=args.use_lap_pe,
        lap_k=args.lap_k,
        lap_graph_k=args.lap_graph_k,
        lap_eig_eps=args.lap_eig_eps,
        lap_alpha_init=args.lap_alpha_init,
        lap_sign_flip=args.lap_sign_flip,
    )


def forward_batch(
    model: ESM2LGCLapPETransformer,
    batch: dict[str, Any],
    device: torch.device,
    return_diagnostics: bool = False,
):
    x = batch["x"].to(device, non_blocking=True)
    y = batch["y"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)
    coords = batch["coords"].to(device, non_blocking=True)
    coord_mask = batch["coord_mask"].to(device, non_blocking=True)

    kwargs = {
        "x": x,
        "coords": coords,
        "mask": mask,
        "coord_mask": coord_mask,
        "return_diagnostics": return_diagnostics,
    }
    if "lap_raw" in batch:
        kwargs["lap_raw"] = batch["lap_raw"].to(device, non_blocking=True)
        kwargs["lap_eig_mask"] = batch["lap_eig_mask"].to(device, non_blocking=True)

    output = model(**kwargs)
    if return_diagnostics:
        return output["logits"], y, mask, output["diagnostics"]
    return output, y, mask


def collect_predictions(
    model: ESM2LGCLapPETransformer,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits, y, mask = forward_batch(model, batch, device)
            valid_logits = logits[mask]
            valid_y = y[mask]
            all_probs.append(torch.sigmoid(valid_logits).detach().cpu().numpy())
            all_labels.append(valid_y.detach().cpu().numpy())
    return np.concatenate(all_labels, axis=0), np.concatenate(all_probs, axis=0)


def evaluate(
    model: ESM2LGCLapPETransformer,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    threshold: float | None = None,
):
    y_true, y_prob = collect_predictions(model, loader, device, amp_enabled)
    if threshold is None:
        threshold, metrics = find_best_threshold(y_true=y_true, y_prob=y_prob, metric_name="mcc")
    else:
        metrics = compute_binary_metrics(y_true=y_true, y_prob=y_prob, threshold=threshold)
    return metrics, threshold


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_lap_stats(path: Path, dataset: RNABindingDataset) -> None:
    rows = []
    for item in dataset:
        stats = item.get("lap_stats")
        if stats:
            rows.append(stats)
    if not rows:
        return
    fieldnames = [
        "protein_id",
        "sequence_length",
        "valid_coord_count",
        "num_connected_components",
        "num_zero_eigenvalues",
        "smallest_nonzero_eigenvalue",
        "largest_selected_eigenvalue",
        "k_requested",
        "k_actual",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in rows)


def method_name(args: argparse.Namespace) -> str:
    if not args.use_lap_pe:
        return "ESM2 + LGC + Transformer"
    return f"ESM2 + LGC + Transformer + LapPE-k{args.lap_k}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the independent ESM2 + LGC + Transformer + LapPE branch.")
    parser.add_argument("--train-dir", type=Path, default=Path("/root/autodl-tmp/features/merged/RNA_Train"))
    parser.add_argument("--val-dir", type=Path, default=Path("/root/autodl-tmp/features/merged/RNA_Valid"))
    parser.add_argument("--test-dir", type=Path, default=Path("/root/autodl-tmp/features/merged/RNA_Test"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--lap-cache-dir", type=Path, default=Path(__file__).resolve().parent / "cache" / "lappe")

    parser.add_argument("--use-lap-pe", dest="use_lap_pe", action="store_true", default=True)
    parser.add_argument("--no-use-lap-pe", dest="use_lap_pe", action="store_false")
    parser.add_argument("--lap-k", type=int, default=16)
    parser.add_argument("--lap-graph-k", type=int, default=16)
    parser.add_argument("--lap-eig-eps", type=float, default=1e-6)
    parser.add_argument("--lap-alpha-init", type=float, default=0.1)
    parser.add_argument("--lap-sign-flip", dest="lap_sign_flip", action="store_true", default=True)
    parser.add_argument("--no-lap-sign-flip", dest="lap_sign_flip", action="store_false")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--input-dim", type=int, default=2560)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--sde-dim", type=int, default=16)
    parser.add_argument("--cutoff", type=float, default=30.0)
    parser.add_argument("--k-neighbors", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-len", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = args.amp and device.type == "cuda"

    base_train = RNABindingDataset(args.train_dir, use_lap_pe=False, max_len=args.max_len)

    dataset_kwargs = {
        "max_len": args.max_len,
        "use_lap_pe": args.use_lap_pe,
        "lap_cache_dir": args.lap_cache_dir,
        "lap_k": args.lap_k,
        "lap_graph_k": args.lap_graph_k,
        "lap_eig_eps": args.lap_eig_eps,
    }
    full_train_dataset = RNABindingDataset(args.train_dir, **dataset_kwargs)
    if args.val_dir is not None:
        train_dataset = full_train_dataset
        val_dataset = RNABindingDataset(args.val_dir, **dataset_kwargs)
        split_protocol = (
            f"explicit_dirs(train={args.train_dir.resolve()}, "
            f"val={args.val_dir.resolve()}, test={args.test_dir.resolve()})"
        )
    else:
        train_indices, val_indices = split_train_val(len(base_train), args.val_ratio, args.seed)
        train_dataset = Subset(full_train_dataset, train_indices)
        val_dataset = Subset(full_train_dataset, val_indices)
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
        f"{'lappe' if args.use_lap_pe else 'baseline'}_K{args.lap_k}_G{args.lap_graph_k}_"
        f"alpha{str(args.lap_alpha_init).replace('.', 'p').replace('-', 'm')}_"
        f"seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "training_log.txt"
    ckpt_path = run_dir / "best_model.pt"

    config = vars(args) | {
        "method": method_name(args),
        "device": str(device),
        "amp_enabled": amp_enabled,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),
        "positive_ratio": pos_ratio,
        "focal_alpha": alpha,
        "split_protocol": split_protocol,
    }
    (run_dir / "config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in config.items()}, indent=2),
        encoding="utf-8",
    )

    print("=" * 80)
    print("Laplacian Structural PE")
    print("=" * 80)
    print(f"Enabled                 : {args.use_lap_pe}")
    print("Graph type              : spatial kNN")
    print(f"Graph k                 : {args.lap_graph_k}")
    print(f"Spectral modes K        : {args.lap_k}")
    print("Laplacian type          : symmetric normalized")
    print(f"Eigenvalue threshold    : {args.lap_eig_eps}")
    print(f"Random sign flip        : {args.lap_sign_flip}")
    print(f"LapPE output dim        : {args.hidden_dim}")
    print(f"Alpha init              : {args.lap_alpha_init}")
    print("=" * 80)
    print(f"METHOD                  : {method_name(args)}")
    print(f"TRAIN_DIR               : {args.train_dir}")
    print(f"TEST_DIR                : {args.test_dir}")
    print(f"RUN_DIR                 : {run_dir}")
    print(f"DEVICE                  : {device}")
    print(f"Train/Val/Test samples  : {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")
    print(f"Positive/Negative       : {int(pos_count)}/{int(neg_count)}")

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

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_steps = 0
        last_diag: dict[str, float] = {}
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            want_diagnostics = args.use_lap_pe and step == 1
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                batch_output = forward_batch(
                    model,
                    batch,
                    device,
                    return_diagnostics=want_diagnostics,
                )
                if want_diagnostics:
                    logits, y, mask, diag = batch_output
                    last_diag = diag
                else:
                    logits, y, mask = batch_output
                valid_logits = logits[mask]
                valid_y = y[mask]
                loss = criterion(valid_logits, valid_y) / args.accum_steps

            scaler.scale(loss).backward()
            if step % args.accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * args.accum_steps
            total_steps += 1

        avg_loss = total_loss / max(total_steps, 1)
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

        diag_text = " ".join(f"{key}={value:.6g}" for key, value in last_diag.items())
        line = (
            f"Epoch {epoch:03d} | loss={avg_loss:.6f} | "
            f"val_mcc={val_metrics['mcc']:.4f} | val_f1={val_metrics['f1']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | val_aupr={val_metrics['aupr']:.4f} | "
            f"thr={val_threshold:.2f} | {diag_text} | {'BEST' if improved else ''}"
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
        "method": method_name(args),
        "lap_pe": bool(args.use_lap_pe),
        "lap_k": args.lap_k if args.use_lap_pe else "",
        "lap_graph_k": args.lap_graph_k if args.use_lap_pe else "",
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
        "lap_alpha_final": model.lap_alpha_value(),
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt_path),
    }
    metric_fields = [
        "method",
        "lap_pe",
        "lap_k",
        "lap_graph_k",
        "val_mcc",
        "test_mcc",
        "test_auc",
        "test_aupr",
        "test_f1",
        "test_precision",
        "test_recall",
        "test_specificity",
        "best_threshold",
        "best_epoch",
        "seed",
        "lap_alpha_final",
        "run_dir",
        "checkpoint",
    ]
    append_csv(run_dir / "metrics.csv", result, metric_fields)
    append_csv(args.output_dir / "metrics.csv", result, metric_fields)
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.use_lap_pe:
        write_lap_stats(run_dir / "lap_pe_statistics.csv", full_train_dataset)

    print("=" * 80)
    print("Independent Test Results on RNA-117_Test")
    print("=" * 80)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
