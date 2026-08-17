"""Feature reader local to the new experiment (no dependency on project src)."""

from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset


def _load(path: Path) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch < 2.0
        return torch.load(path, map_location="cpu")


def _find_confidence(data: Dict[str, Any], length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return confidence and an explicit missingness mask without inventing pLDDT."""
    for key in ("plddt", "pLDDT", "confidence", "structure_confidence"):
        value = data.get(key)
        if torch.is_tensor(value) and value.numel() == length:
            value = value.float().reshape(length)
            valid = torch.isfinite(value)
            return torch.nan_to_num(value, nan=0.0), valid
    return torch.zeros(length, dtype=torch.float32), torch.zeros(length, dtype=torch.bool)


class RNABindingFeatures(Dataset):
    """Reads the merged `.pt` format used by the existing Stage-2 baseline."""

    def __init__(self, feature_dir: str | Path):
        self.feature_dir = Path(feature_dir)
        self.files = sorted(self.feature_dir.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt feature files in {self.feature_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        path = self.files[index]
        data = _load(path)
        x = data["esm2_embedding"].float()
        coords = data["ca_coords"].float()
        y = data["label"].float()
        length = x.shape[0]
        if x.ndim != 2 or coords.shape != (length, 3) or y.shape != (length,):
            raise ValueError(f"Invalid tensors in {path}: x={x.shape}, coords={coords.shape}, y={y.shape}")
        coord_mask = data.get("coord_mask", torch.isfinite(coords).all(dim=-1)).bool()
        if coord_mask.shape != (length,):
            raise ValueError(f"Invalid coord_mask in {path}: {coord_mask.shape}")
        label_mask = torch.isfinite(y)
        confidence, confidence_mask = _find_confidence(data, length)
        return {
            "id": str(data.get("id", path.stem)),
            "file": str(path),
            "length": length,
            "x": x,
            "coords": torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0),
            "coord_mask": coord_mask,
            "y": torch.nan_to_num(y, nan=0.0),
            "label_mask": label_mask,
            "confidence": confidence,
            "confidence_mask": confidence_mask,
        }


def pad_collate(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    batch_size = len(items)
    max_len = max(item["length"] for item in items)
    feature_dim = items[0]["x"].shape[-1]
    x = torch.zeros(batch_size, max_len, feature_dim)
    coords = torch.zeros(batch_size, max_len, 3)
    y = torch.zeros(batch_size, max_len)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    coord_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    label_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    confidence = torch.zeros(batch_size, max_len)
    confidence_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    for row, item in enumerate(items):
        length = item["length"]
        x[row, :length] = item["x"]
        coords[row, :length] = item["coords"]
        y[row, :length] = item["y"]
        mask[row, :length] = True
        coord_mask[row, :length] = item["coord_mask"]
        label_mask[row, :length] = item["label_mask"]
        confidence[row, :length] = item["confidence"]
        confidence_mask[row, :length] = item["confidence_mask"]
    return {
        "ids": [item["id"] for item in items],
        "files": [item["file"] for item in items],
        "x": x,
        "coords": coords,
        "y": y,
        "mask": mask,
        "coord_mask": coord_mask,
        "label_mask": label_mask,
        "confidence": confidence,
        "confidence_mask": confidence_mask,
    }
