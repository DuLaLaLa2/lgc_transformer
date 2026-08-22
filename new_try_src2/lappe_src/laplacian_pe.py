from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


@dataclass
class LaplacianPEStats:
    protein_id: str
    sequence_length: int
    valid_coord_count: int
    num_connected_components: int
    num_zero_eigenvalues: int
    smallest_nonzero_eigenvalue: float
    largest_selected_eigenvalue: float
    k_requested: int
    k_actual: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_knn_adjacency(
    coords: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    graph_k: int = 16,
) -> torch.Tensor:
    """Build an undirected binary kNN adjacency from C-alpha distances."""
    if coords.ndim != 2 or coords.shape[-1] != 3:
        raise ValueError(f"coords must be [L, 3], got {tuple(coords.shape)}")
    if graph_k < 1:
        raise ValueError(f"graph_k must be >= 1, got {graph_k}")

    device = coords.device
    length = coords.shape[0]
    if valid_mask is None:
        valid_mask = torch.isfinite(coords).all(dim=-1)
    valid_mask = valid_mask.to(device=device, dtype=torch.bool)
    if valid_mask.shape != (length,):
        raise ValueError(f"valid_mask must be [L], got {tuple(valid_mask.shape)}")

    adjacency = torch.zeros(length, length, dtype=torch.float32, device=device)
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).flatten()
    valid_count = int(valid_idx.numel())
    if valid_count <= 1:
        return adjacency

    valid_coords = torch.nan_to_num(coords[valid_idx].float(), nan=0.0, posinf=0.0, neginf=0.0)
    dist = torch.cdist(valid_coords, valid_coords)
    dist.fill_diagonal_(float("inf"))

    k_eff = min(graph_k, valid_count - 1)
    knn_idx = torch.topk(dist, k=k_eff, dim=-1, largest=False).indices

    local_adj = torch.zeros(valid_count, valid_count, dtype=torch.float32, device=device)
    rows = torch.arange(valid_count, device=device).unsqueeze(1).expand(valid_count, k_eff)
    local_adj[rows, knn_idx] = 1.0
    local_adj = torch.maximum(local_adj, local_adj.T)
    local_adj.fill_diagonal_(0.0)

    global_rows = valid_idx[:, None].expand(valid_count, valid_count)
    global_cols = valid_idx[None, :].expand(valid_count, valid_count)
    adjacency[global_rows, global_cols] = local_adj
    return adjacency


def normalized_laplacian(adjacency: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"adjacency must be [L, L], got {tuple(adjacency.shape)}")
    adjacency = torch.nan_to_num(adjacency.float(), nan=0.0, posinf=0.0, neginf=0.0)
    adjacency = torch.maximum(adjacency, adjacency.T)
    adjacency.fill_diagonal_(0.0)
    degree = adjacency.sum(dim=-1)
    degree_inv_sqrt = degree.clamp(min=eps).pow(-0.5)
    scaled_adj = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
    lap = torch.eye(adjacency.shape[0], dtype=adjacency.dtype, device=adjacency.device) - scaled_adj
    return torch.nan_to_num(lap, nan=0.0, posinf=0.0, neginf=0.0)


def count_connected_components(adjacency: torch.Tensor, valid_mask: torch.Tensor | None = None) -> int:
    length = adjacency.shape[0]
    if valid_mask is None:
        valid_mask = torch.ones(length, dtype=torch.bool, device=adjacency.device)
    valid_mask = valid_mask.bool().cpu()
    adj_cpu = adjacency.detach().cpu().bool()
    seen = torch.zeros(length, dtype=torch.bool)
    components = 0

    for start in range(length):
        if not valid_mask[start] or seen[start]:
            continue
        components += 1
        stack = [start]
        seen[start] = True
        while stack:
            node = stack.pop()
            neighbors = torch.nonzero(adj_cpu[node] & valid_mask & ~seen, as_tuple=False).flatten().tolist()
            for neighbor in neighbors:
                seen[neighbor] = True
                stack.append(int(neighbor))
    return components


def compute_raw_laplacian_pe(
    coords: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    k_eigenvectors: int = 16,
    graph_k: int = 16,
    eig_eps: float = 1e-6,
    protein_id: str = "",
) -> dict[str, Any]:
    """Compute padded low-frequency non-trivial normalized-Laplacian eigenvectors."""
    if k_eigenvectors < 1:
        raise ValueError(f"k_eigenvectors must be >= 1, got {k_eigenvectors}")
    if coords.ndim != 2 or coords.shape[-1] != 3:
        raise ValueError(f"coords must be [L, 3], got {tuple(coords.shape)}")

    coords = torch.nan_to_num(coords.detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0)
    length = coords.shape[0]
    if valid_mask is None:
        valid_mask = torch.isfinite(coords).all(dim=-1)
    valid_mask = valid_mask.detach().cpu().bool()
    if valid_mask.shape != (length,):
        raise ValueError(f"{protein_id}: valid_mask length {valid_mask.shape[0]} != coords length {length}")

    raw = torch.zeros(length, k_eigenvectors, dtype=torch.float32)
    eig_mask = torch.zeros(k_eigenvectors, dtype=torch.bool)
    adjacency = build_knn_adjacency(coords, valid_mask=valid_mask, graph_k=graph_k)
    components = count_connected_components(adjacency, valid_mask)

    valid_idx = torch.nonzero(valid_mask, as_tuple=False).flatten()
    valid_count = int(valid_idx.numel())
    if valid_count <= 1:
        eigenvalues = torch.empty(0, dtype=torch.float32)
        selected_values = torch.empty(0, dtype=torch.float32)
    else:
        sub_adj = adjacency[valid_idx][:, valid_idx]
        lap = normalized_laplacian(sub_adj, eps=eig_eps)
        eigenvalues, eigenvectors = torch.linalg.eigh(lap)
        eigenvalues = torch.nan_to_num(eigenvalues, nan=0.0, posinf=0.0, neginf=0.0)
        eigenvectors = torch.nan_to_num(eigenvectors, nan=0.0, posinf=0.0, neginf=0.0)
        valid_eigs = eigenvalues > eig_eps
        candidate_values = eigenvalues[valid_eigs]
        candidate_vectors = eigenvectors[:, valid_eigs]
        k_actual = min(k_eigenvectors, candidate_vectors.shape[1])
        if k_actual > 0:
            raw[valid_idx, :k_actual] = candidate_vectors[:, :k_actual].float()
            eig_mask[:k_actual] = True
            selected_values = candidate_values[:k_actual].float()
        else:
            selected_values = torch.empty(0, dtype=torch.float32)

    if valid_count > 1:
        zero_count = int((eigenvalues <= eig_eps).sum().item())
        nonzero_values = eigenvalues[eigenvalues > eig_eps]
    else:
        zero_count = valid_count
        nonzero_values = torch.empty(0, dtype=torch.float32)

    stats = LaplacianPEStats(
        protein_id=protein_id,
        sequence_length=length,
        valid_coord_count=valid_count,
        num_connected_components=components,
        num_zero_eigenvalues=zero_count,
        smallest_nonzero_eigenvalue=float(nonzero_values[0].item()) if nonzero_values.numel() else float("nan"),
        largest_selected_eigenvalue=float(selected_values[-1].item()) if selected_values.numel() else float("nan"),
        k_requested=k_eigenvectors,
        k_actual=int(eig_mask.sum().item()),
    )

    if not torch.isfinite(raw).all():
        raise FloatingPointError(f"{protein_id}: raw LapPE contains NaN/Inf")
    if eigenvalues.numel() and not torch.isfinite(eigenvalues).all():
        raise FloatingPointError(f"{protein_id}: Laplacian eigenvalues contain NaN/Inf")

    return {
        "protein_id": protein_id,
        "eigenvalues": eigenvalues.float(),
        "eigenvectors": raw,
        "eig_mask": eig_mask,
        "adjacency": adjacency,
        "stats": stats.to_dict(),
    }


def load_or_compute_raw_laplacian_pe(
    cache_path: Path,
    coords: torch.Tensor,
    valid_mask: torch.Tensor,
    k_eigenvectors: int,
    graph_k: int,
    eig_eps: float,
    protein_id: str,
) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            cached = torch.load(cache_path, map_location="cpu")
        if (
            int(cached.get("k", -1)) == k_eigenvectors
            and int(cached.get("graph_k", -1)) == graph_k
            and int(cached.get("length", -1)) == coords.shape[0]
            and "eigenvectors" in cached
        ):
            return cached

    result = compute_raw_laplacian_pe(
        coords=coords,
        valid_mask=valid_mask,
        k_eigenvectors=k_eigenvectors,
        graph_k=graph_k,
        eig_eps=eig_eps,
        protein_id=protein_id,
    )
    payload = {
        "protein_id": protein_id,
        "length": int(coords.shape[0]),
        "k": int(k_eigenvectors),
        "graph_k": int(graph_k),
        "eig_eps": float(eig_eps),
        "eigenvalues": result["eigenvalues"],
        "eigenvectors": result["eigenvectors"],
        "eig_mask": result["eig_mask"],
        "stats": result["stats"],
    }
    torch.save(payload, cache_path)
    return payload


class LapPEEncoder(nn.Module):
    def __init__(self, k_eigenvectors: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        hidden = min(128, d_model)
        self.net = nn.Sequential(
            nn.Linear(k_eigenvectors, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )

    def forward(self, raw_pe: torch.Tensor) -> torch.Tensor:
        return self.net(raw_pe)


class LaplacianStructuralPE(nn.Module):
    def __init__(
        self,
        k_eigenvectors: int,
        d_model: int,
        graph_k: int = 16,
        eig_eps: float = 1e-6,
        alpha_init: float = 0.1,
        sign_flip: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.k_eigenvectors = k_eigenvectors
        self.d_model = d_model
        self.graph_k = graph_k
        self.eig_eps = eig_eps
        self.sign_flip = sign_flip
        self.encoder = LapPEEncoder(k_eigenvectors, d_model, dropout)
        self.lap_alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def _apply_sign_flip(self, raw_pe: torch.Tensor, eig_mask: torch.Tensor | None = None) -> torch.Tensor:
        if not (self.training and self.sign_flip):
            return raw_pe
        sign_shape = raw_pe.shape[:-2] + (1, raw_pe.shape[-1])
        signs = torch.randint(0, 2, sign_shape, device=raw_pe.device, dtype=torch.long)
        signs = signs.to(raw_pe.dtype).mul(2.0).sub(1.0)
        if eig_mask is not None:
            signs = torch.where(eig_mask.unsqueeze(-2).bool(), signs, torch.ones_like(signs))
        return raw_pe * signs

    def forward(
        self,
        ca_coords: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        raw_pe: torch.Tensor | None = None,
        eig_mask: torch.Tensor | None = None,
        return_debug: bool = False,
    ):
        if raw_pe is None:
            if ca_coords is None:
                raise ValueError("Either raw_pe or ca_coords must be provided.")
            if ca_coords.ndim == 2:
                result = compute_raw_laplacian_pe(
                    ca_coords.detach().cpu(),
                    valid_mask.detach().cpu() if valid_mask is not None else None,
                    k_eigenvectors=self.k_eigenvectors,
                    graph_k=self.graph_k,
                    eig_eps=self.eig_eps,
                )
                raw_pe = result["eigenvectors"].to(ca_coords.device)
                eig_mask = result["eig_mask"].to(ca_coords.device)
                debug = result["stats"]
            elif ca_coords.ndim == 3:
                raws, masks, stats = [], [], []
                for b in range(ca_coords.shape[0]):
                    result = compute_raw_laplacian_pe(
                        ca_coords[b].detach().cpu(),
                        valid_mask[b].detach().cpu() if valid_mask is not None else None,
                        k_eigenvectors=self.k_eigenvectors,
                        graph_k=self.graph_k,
                        eig_eps=self.eig_eps,
                    )
                    raws.append(result["eigenvectors"])
                    masks.append(result["eig_mask"])
                    stats.append(result["stats"])
                raw_pe = torch.stack(raws).to(ca_coords.device)
                eig_mask = torch.stack(masks).to(ca_coords.device)
                debug = stats
            else:
                raise ValueError(f"ca_coords must be [L,3] or [B,L,3], got {tuple(ca_coords.shape)}")
        else:
            debug = None

        if raw_pe.shape[-1] != self.k_eigenvectors:
            raise ValueError(f"raw_pe last dim {raw_pe.shape[-1]} != expected {self.k_eigenvectors}")
        if eig_mask is not None:
            raw_pe = raw_pe * eig_mask.to(raw_pe.device).bool().unsqueeze(-2).to(raw_pe.dtype)

        raw_pe = self._apply_sign_flip(raw_pe, eig_mask=eig_mask)
        lap_pe = self.encoder(raw_pe)
        if valid_mask is not None:
            lap_pe = lap_pe * valid_mask.to(lap_pe.device).bool().unsqueeze(-1).to(lap_pe.dtype)
        lap_pe = torch.nan_to_num(lap_pe, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(lap_pe).all():
            raise FloatingPointError("Encoded LapPE contains NaN/Inf")

        if return_debug:
            return lap_pe, debug
        return lap_pe

