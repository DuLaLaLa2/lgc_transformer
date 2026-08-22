from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import torch


def _safe_cache_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def compute_hard_negative_mask(
    labels: torch.Tensor,
    coords: torch.Tensor,
    valid_mask: torch.Tensor,
    distance_cutoff: float = 10.0,
    protein_id: str = "",
) -> dict[str, Any]:
    """只用单个蛋白自身的真实标签和 Cα 坐标定义 hard negatives。"""
    if labels.ndim != 1:
        raise ValueError(f"{protein_id}: labels 必须是 [L]，当前 {tuple(labels.shape)}")
    if coords.ndim != 2 or coords.shape[-1] != 3:
        raise ValueError(f"{protein_id}: coords 必须是 [L, 3]，当前 {tuple(coords.shape)}")
    if valid_mask.shape != labels.shape:
        raise ValueError(f"{protein_id}: valid_mask 长度与 labels 不一致")

    labels = labels.detach().cpu().float()
    coords = torch.nan_to_num(coords.detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0)
    valid_mask = valid_mask.detach().cpu().bool()

    positive_mask = (labels > 0.5) & valid_mask
    negative_mask = (labels <= 0.5) & valid_mask
    hard_mask = torch.zeros_like(valid_mask)
    min_distance = torch.full_like(labels, float("inf"), dtype=torch.float32)

    if int(positive_mask.sum().item()) > 0 and int(negative_mask.sum().item()) > 0:
        pos_coords = coords[positive_mask]
        neg_coords = coords[negative_mask]
        dist = torch.cdist(neg_coords, pos_coords)
        neg_min = dist.min(dim=1).values
        neg_indices = torch.nonzero(negative_mask, as_tuple=False).flatten()
        min_distance[neg_indices] = neg_min
        hard_mask[neg_indices] = neg_min <= float(distance_cutoff)

    hard_mask = hard_mask & negative_mask
    easy_mask = negative_mask & (~hard_mask)
    positive_count = int(positive_mask.sum().item())
    negative_count = int(negative_mask.sum().item())
    hard_count = int(hard_mask.sum().item())
    finite_min = min_distance[negative_mask & torch.isfinite(min_distance)]

    stats = {
        "protein_id": protein_id,
        "length": int(labels.shape[0]),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "hard_negative_count": hard_count,
        "hard_negative_ratio": hard_count / max(negative_count, 1),
        "mean_min_distance_to_positive": float(finite_min.mean().item()) if finite_min.numel() else float("nan"),
    }
    return {
        "protein_id": protein_id,
        "length": int(labels.shape[0]),
        "hard_negative_mask": hard_mask,
        "easy_negative_mask": easy_mask,
        "min_distance_to_positive": min_distance,
        "stats": stats,
    }


def load_or_compute_hard_negative_mask(
    cache_dir: Path,
    split_name: str,
    protein_id: str,
    labels: torch.Tensor,
    coords: torch.Tensor,
    valid_mask: torch.Tensor,
    distance_cutoff: float,
) -> dict[str, Any]:
    """缓存 hard-negative mask，避免每个 epoch 重复计算固定几何关系。"""
    path = cache_dir / "hard_negative_masks" / split_name / f"{_safe_cache_name(protein_id)}_d{distance_cutoff:g}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            cached = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            cached = torch.load(path, map_location="cpu")
        if int(cached.get("length", -1)) == labels.shape[0]:
            return cached

    payload = compute_hard_negative_mask(
        labels=labels,
        coords=coords,
        valid_mask=valid_mask,
        distance_cutoff=distance_cutoff,
        protein_id=protein_id,
    )
    torch.save(payload, path)
    return payload


def write_hard_negative_statistics(path: Path, rows: list[dict[str, Any]]) -> None:
    """保存每个训练蛋白的 hard-negative 比例，便于检查 10 Å cutoff 是否合理。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "protein_id",
        "length",
        "positive_count",
        "negative_count",
        "hard_negative_count",
        "hard_negative_ratio",
        "mean_min_distance_to_positive",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)

