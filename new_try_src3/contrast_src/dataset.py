from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .hard_negative_mining import load_or_compute_hard_negative_mask


def safe_torch_load(path: Path) -> dict[str, Any]:
    """兼容不同 PyTorch 版本读取 merged `.pt` 特征文件。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class RNABindingDataset(Dataset):
    """读取原 baseline 使用的 merged 特征，不修改任何原始数据。"""

    def __init__(
        self,
        feature_dir: str | Path,
        indices: list[int] | None = None,
        max_len: int | None = None,
        with_hard_negative: bool = False,
        hard_negative_cache_dir: str | Path | None = None,
        hard_negative_distance: float = 10.0,
    ):
        self.feature_dir = Path(feature_dir)
        self.files = sorted(self.feature_dir.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt files found in {self.feature_dir}")
        if indices is not None:
            self.files = [self.files[i] for i in indices]
        self.max_len = max_len
        self.with_hard_negative = with_hard_negative
        self.hard_negative_cache_dir = Path(hard_negative_cache_dir) if hard_negative_cache_dir is not None else None
        self.hard_negative_distance = hard_negative_distance

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        path = self.files[idx]
        data = safe_torch_load(path)
        x = data["esm2_embedding"].float()
        coords = data["ca_coords"].float()
        y = data["label"].float()
        coord_mask = data.get("coord_mask", torch.isfinite(coords).all(dim=-1)).bool()
        protein_id = str(data.get("id", path.stem))
        length = int(data.get("length", x.shape[0]))

        if x.ndim != 2:
            raise ValueError(f"{path.name}: esm2_embedding 必须是 [L, D]，当前 {tuple(x.shape)}")
        if coords.ndim != 2 or coords.shape[-1] != 3:
            raise ValueError(f"{path.name}: ca_coords 必须是 [L, 3]，当前 {tuple(coords.shape)}")
        if y.ndim != 1:
            raise ValueError(f"{path.name}: label 必须是 [L]，当前 {tuple(y.shape)}")
        actual_len = x.shape[0]
        if coords.shape[0] != actual_len or y.shape[0] != actual_len or coord_mask.shape[0] != actual_len:
            raise ValueError(
                f"{path.name}: 长度不一致 x={actual_len}, coords={coords.shape[0]}, "
                f"label={y.shape[0]}, coord_mask={coord_mask.shape[0]}"
            )
        if length != actual_len:
            raise ValueError(f"{path.name}: metadata length {length} != actual length {actual_len}")

        if self.max_len is not None and actual_len > self.max_len:
            x = x[: self.max_len]
            coords = coords[: self.max_len]
            coord_mask = coord_mask[: self.max_len]
            y = y[: self.max_len]
            actual_len = self.max_len

        coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
        item: dict[str, Any] = {
            "id": protein_id,
            "file": str(path),
            "length": actual_len,
            "x": x,
            "coords": coords,
            "coord_mask": coord_mask,
            "y": y,
        }

        if self.with_hard_negative:
            if self.hard_negative_cache_dir is None:
                raise ValueError("with_hard_negative=True 时必须提供 hard_negative_cache_dir")
            payload = load_or_compute_hard_negative_mask(
                cache_dir=self.hard_negative_cache_dir,
                split_name=self.feature_dir.name,
                protein_id=protein_id,
                labels=y,
                coords=coords,
                valid_mask=coord_mask,
                distance_cutoff=self.hard_negative_distance,
            )
            hard = payload["hard_negative_mask"].bool()
            easy = payload["easy_negative_mask"].bool()
            if hard.shape != (actual_len,) or easy.shape != (actual_len,):
                raise ValueError(f"{path.name}: hard-negative cache 长度不一致")
            item["hard_negative_mask"] = hard
            item["easy_negative_mask"] = easy
            item["hard_negative_stats"] = payload.get("stats", {})

        return item


def pad_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """将变长蛋白 padding 成 batch，不改变 residue 顺序和标签。"""
    batch_size = len(batch)
    max_len = max(item["length"] for item in batch)
    feat_dim = batch[0]["x"].shape[-1]

    x = torch.zeros(batch_size, max_len, feat_dim, dtype=torch.float32)
    coords = torch.zeros(batch_size, max_len, 3, dtype=torch.float32)
    coord_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    y = torch.zeros(batch_size, max_len, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    output: dict[str, Any] = {
        "ids": [],
        "files": [],
        "lengths": torch.zeros(batch_size, dtype=torch.long),
        "x": x,
        "coords": coords,
        "coord_mask": coord_mask,
        "y": y,
        "mask": mask,
        "hard_negative_stats": [item.get("hard_negative_stats", {}) for item in batch],
    }

    has_hard = "hard_negative_mask" in batch[0]
    if has_hard:
        output["hard_negative_mask"] = torch.zeros(batch_size, max_len, dtype=torch.bool)
        output["easy_negative_mask"] = torch.zeros(batch_size, max_len, dtype=torch.bool)

    for row, item in enumerate(batch):
        length = item["length"]
        x[row, :length] = item["x"]
        coords[row, :length] = item["coords"]
        coord_mask[row, :length] = item["coord_mask"]
        y[row, :length] = item["y"]
        mask[row, :length] = True
        output["ids"].append(item["id"])
        output["files"].append(item["file"])
        output["lengths"][row] = length
        if has_hard:
            output["hard_negative_mask"][row, :length] = item["hard_negative_mask"]
            output["easy_negative_mask"][row, :length] = item["easy_negative_mask"]

    return output

