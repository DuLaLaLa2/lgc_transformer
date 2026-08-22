from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .laplacian_pe import load_or_compute_raw_laplacian_pe


def safe_torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _safe_cache_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


class RNABindingDataset(Dataset):
    """Reads the same merged `.pt` files used by the original LGC baseline."""

    def __init__(
        self,
        feature_dir: str | Path,
        indices: list[int] | None = None,
        max_len: int | None = None,
        use_lap_pe: bool = True,
        lap_cache_dir: str | Path | None = None,
        lap_k: int = 16,
        lap_graph_k: int = 16,
        lap_eig_eps: float = 1e-6,
    ):
        self.feature_dir = Path(feature_dir)
        self.files = sorted(self.feature_dir.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt files found in {self.feature_dir}")
        if indices is not None:
            self.files = [self.files[i] for i in indices]

        self.max_len = max_len
        self.use_lap_pe = use_lap_pe
        self.lap_cache_dir = Path(lap_cache_dir) if lap_cache_dir is not None else None
        self.lap_k = lap_k
        self.lap_graph_k = lap_graph_k
        self.lap_eig_eps = lap_eig_eps

    def __len__(self) -> int:
        return len(self.files)

    def _lap_cache_path(self, protein_id: str, path: Path) -> Path:
        if self.lap_cache_dir is None:
            raise ValueError("lap_cache_dir is required when use_lap_pe=True")
        split_name = self.feature_dir.name
        cache_name = f"{_safe_cache_name(protein_id or path.stem)}_K{self.lap_k}_G{self.lap_graph_k}.pt"
        return self.lap_cache_dir / split_name / cache_name

    def __getitem__(self, idx: int) -> dict[str, Any]:
        path = self.files[idx]
        data = safe_torch_load(path)

        x = data["esm2_embedding"].float()
        coords = data["ca_coords"].float()
        y = data["label"].float()
        coord_mask = data.get("coord_mask", torch.isfinite(coords).all(dim=-1)).bool()
        seq_id = str(data.get("id", path.stem))
        sequence = str(data.get("sequence", ""))
        length = int(data.get("length", x.shape[0]))

        if x.ndim != 2:
            raise ValueError(f"{path.name}: esm2_embedding must be [L, D], got {tuple(x.shape)}")
        if coords.ndim != 2 or coords.shape[-1] != 3:
            raise ValueError(f"{path.name}: ca_coords must be [L, 3], got {tuple(coords.shape)}")
        if y.ndim != 1:
            raise ValueError(f"{path.name}: label must be [L], got {tuple(y.shape)}")

        actual_len = x.shape[0]
        if coords.shape[0] != actual_len or y.shape[0] != actual_len or coord_mask.shape[0] != actual_len:
            raise ValueError(
                f"{path.name}: length mismatch x={actual_len}, coords={coords.shape[0]}, "
                f"label={y.shape[0]}, coord_mask={coord_mask.shape[0]}"
            )
        if length != actual_len:
            raise ValueError(f"{path.name}: metadata length {length} != actual length {actual_len}")

        if self.max_len is not None and actual_len > self.max_len:
            x = x[: self.max_len]
            coords = coords[: self.max_len]
            coord_mask = coord_mask[: self.max_len]
            y = y[: self.max_len]
            sequence = sequence[: self.max_len]
            actual_len = self.max_len

        coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
        item: dict[str, Any] = {
            "id": seq_id,
            "file": str(path),
            "sequence": sequence,
            "length": actual_len,
            "x": x,
            "coords": coords,
            "coord_mask": coord_mask,
            "y": y,
        }

        if self.use_lap_pe:
            cache = load_or_compute_raw_laplacian_pe(
                cache_path=self._lap_cache_path(seq_id, path),
                coords=coords,
                valid_mask=coord_mask,
                k_eigenvectors=self.lap_k,
                graph_k=self.lap_graph_k,
                eig_eps=self.lap_eig_eps,
                protein_id=seq_id,
            )
            raw = cache["eigenvectors"].float()
            eig_mask = cache.get("eig_mask", torch.isfinite(raw).any(dim=0)).bool()
            if raw.shape != (actual_len, self.lap_k):
                raise ValueError(f"{path.name}: cached LapPE shape {tuple(raw.shape)} != {(actual_len, self.lap_k)}")
            item["lap_raw"] = raw
            item["lap_eig_mask"] = eig_mask
            item["lap_stats"] = cache.get("stats", {})

        return item


def pad_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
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
        "lap_stats": [item.get("lap_stats", {}) for item in batch],
    }

    has_lap = "lap_raw" in batch[0]
    if has_lap:
        lap_k = batch[0]["lap_raw"].shape[-1]
        output["lap_raw"] = torch.zeros(batch_size, max_len, lap_k, dtype=torch.float32)
        output["lap_eig_mask"] = torch.zeros(batch_size, lap_k, dtype=torch.bool)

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
        if has_lap:
            output["lap_raw"][row, :length] = item["lap_raw"]
            output["lap_eig_mask"][row] = item["lap_eig_mask"]

    return output

