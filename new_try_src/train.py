"""Train the independent relation-disentangled LGC experiment.

This is intentionally a small, explicit runner: model selection is by validation
AUPRC, thresholds are chosen on validation only, and the test set is evaluated
only after the best checkpoint has been selected.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data import RNABindingFeatures, pad_collate
from src.metrics import metrics, validation_threshold
from src.model import RelationDisentangledLGCTransformer


ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def manifest_indices(dataset: RNABindingFeatures, manifest: Path) -> tuple[list[int], list[int]]:
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"file", "split"}.issubset(rows[0]):
        raise ValueError("split manifest needs CSV columns: file,split")
    assignments = {str(Path(row["file"]).name): row["split"].strip().lower() for row in rows}
    unknown = set(assignments) - {path.name for path in dataset.files}
    if unknown:
        raise ValueError(f"Manifest references files outside train-dir, e.g. {sorted(unknown)[:3]}")
    train = [i for i, path in enumerate(dataset.files) if assignments.get(path.name) == "train"]
    val = [i for i, path in enumerate(dataset.files) if assignments.get(path.name) == "val"]
    if not train or not val:
        raise ValueError("Manifest must assign at least one train and one val file in --train-dir")
    return train, val


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, probabilities = [], []
    with torch.no_grad():
        for batch in loader:
            tensors = {key: batch[key].to(device) for key in ("x", "coords", "mask", "coord_mask", "confidence", "confidence_mask", "y", "label_mask")}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(**{key: tensors[key] for key in ("x", "coords", "mask", "coord_mask", "confidence", "confidence_mask")})
            observed = tensors["mask"] & tensors["label_mask"]
            labels.append(tensors["y"][observed].cpu().numpy())
            probabilities.append(logits[observed].sigmoid().cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def positive_weight(dataset: Subset) -> float:
    positives = total = 0
    for item in dataset:
        observed = item["label_mask"]
        positives += item["y"][observed].sum().item()
        total += observed.sum().item()
    return min((total - positives) / max(positives, 1), 30.0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, default=ROOT / "features" / "merged" / "RNA-495_Train")
    parser.add_argument("--val-dir", type=Path, help="Explicit validation feature directory")
    parser.add_argument("--test-dir", type=Path, default=ROOT / "features" / "merged" / "RNA-117_Test")
    parser.add_argument("--split-manifest", type=Path, help="Formal family/group split CSV with file,split columns")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--mode", choices=("soft_specialized", "mixed", "no_sequence"), default="soft_specialized")
    parser.add_argument("--distance-only", action="store_true", help="E1 ablation: remove local-frame direction/orientation")
    parser.add_argument("--no-residue-gate", action="store_true", help="M1/E3 ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=2048)
    parser.add_argument("--geo-hidden", type=int, default=64)
    parser.add_argument("--pair-chunk-size", type=int, default=128)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = args.amp and device.type == "cuda"
    full_train = RNABindingFeatures(args.train_dir)
    test = RNABindingFeatures(args.test_dir)
    if args.val_dir and args.split_manifest:
        raise ValueError("Use either --val-dir or --split-manifest, not both.")
    if args.val_dir:
        train = full_train
        val = RNABindingFeatures(args.val_dir)
        split_protocol = f"explicit_directories:train={args.train_dir.resolve()};val={args.val_dir.resolve()};test={args.test_dir.resolve()}"
    elif args.split_manifest:
        train_indices, val_indices = manifest_indices(full_train, args.split_manifest)
        split_protocol = f"manifest:{args.split_manifest.resolve()}"
        train, val = Subset(full_train, train_indices), Subset(full_train, val_indices)
    else:
        raise ValueError(
            "Validation set not supplied. Set val_dir in run_from_vscode.py, "
            "or provide split_manifest for a within-training-directory split."
        )
    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda", collate_fn=pad_collate)
    train_loader = DataLoader(train, shuffle=True, **loader_args)
    val_loader = DataLoader(val, shuffle=False, **loader_args)
    test_loader = DataLoader(test, shuffle=False, **loader_args)
    model = RelationDisentangledLGCTransformer(
        hidden_dim=args.hidden_dim, num_layers=args.layers, num_heads=args.heads, ffn_dim=args.ffn_dim,
        geo_hidden=args.geo_hidden, pair_chunk_size=args.pair_chunk_size,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        mode=args.mode, use_direction=not args.distance_only, use_residue_gate=not args.no_residue_gate,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight(train), device=device))
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    run_name = f"{args.mode}_dir{int(not args.distance_only)}_gate{int(not args.no_residue_gate)}_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {"device": str(device), "amp_enabled": amp_enabled, "split_protocol": split_protocol, "train_samples": len(train), "val_samples": len(val), "test_samples": len(test), "positive_weight": float(criterion.pos_weight.item())}
    (run_dir / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in config.items()}, indent=2), encoding="utf-8")
    best_auprc, best_epoch, bad_epochs = -float("inf"), 0, 0
    checkpoint = run_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = steps = 0
        for step, batch in enumerate(train_loader, start=1):
            tensors = {key: batch[key].to(device) for key in ("x", "coords", "mask", "coord_mask", "confidence", "confidence_mask", "y", "label_mask")}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(**{key: tensors[key] for key in ("x", "coords", "mask", "coord_mask", "confidence", "confidence_mask")})
                observed = tensors["mask"] & tensors["label_mask"]
                loss = criterion(logits[observed], tensors["y"][observed]) / args.accum_steps
            scaler.scale(loss).backward()
            if step % args.accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * args.accum_steps
            steps += 1
        y_val, p_val = evaluate(model, val_loader, device, amp_enabled)
        threshold, val_metrics = validation_threshold(y_val, p_val)
        improved = val_metrics["auprc"] > best_auprc
        if improved:
            best_auprc, best_epoch, bad_epochs = val_metrics["auprc"], epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "threshold": threshold, "config": config}, checkpoint)
        else:
            bad_epochs += 1
        print(f"epoch={epoch:03d} loss={total_loss / max(steps, 1):.5f} val_auprc={val_metrics['auprc']:.4f} val_mcc={val_metrics['mcc']:.4f} {'BEST' if improved else ''}")
        if bad_epochs >= args.patience:
            break
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    y_test, p_test = evaluate(model, test_loader, device, amp_enabled)
    report = {"best_epoch": best_epoch, "validation_auprc": best_auprc, "test": metrics(y_test, p_test, state["threshold"]), "timestamp_utc": datetime.now(timezone.utc).isoformat(), "split_protocol": split_protocol}
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
