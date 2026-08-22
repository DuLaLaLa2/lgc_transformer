from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
ROOT_STR = str(ROOT)
sys.path = [path for path in sys.path if path != ROOT_STR]
sys.path.insert(0, ROOT_STR)

from src.models.lgc import LocalGeometricContext
from src.models.sde import SpatialDistanceEncoder

from .laplacian_pe import LaplacianStructuralPE


class ESM2LGCLapPETransformer(nn.Module):
    """ESM2 + LGC + optional LapPE + unchanged standard Transformer."""

    def __init__(
        self,
        input_dim: int = 2560,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
        sde_dim: int = 16,
        cutoff: float = 30.0,
        k_neighbors: int = 16,
        use_lap_pe: bool = True,
        lap_k: int = 16,
        lap_graph_k: int = 16,
        lap_eig_eps: float = 1e-6,
        lap_alpha_init: float = 0.1,
        lap_sign_flip: bool = True,
    ):
        super().__init__()
        self.use_lap_pe = use_lap_pe

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.spatial_encoder = SpatialDistanceEncoder(num_basis=sde_dim, cutoff=cutoff)
        self.lgc = LocalGeometricContext(
            hidden_dim=hidden_dim,
            sde_dim=sde_dim,
            k_neighbors=k_neighbors,
            dropout=dropout,
        )

        if use_lap_pe:
            self.lap_pe = LaplacianStructuralPE(
                k_eigenvectors=lap_k,
                d_model=hidden_dim,
                graph_k=lap_graph_k,
                eig_eps=lap_eig_eps,
                alpha_init=lap_alpha_init,
                sign_flip=lap_sign_flip,
                dropout=dropout,
            )
        else:
            self.lap_pe = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def lap_alpha_value(self) -> float:
        if self.lap_pe is None:
            return 0.0
        return float(self.lap_pe.lap_alpha.detach().cpu().item())

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        mask: torch.Tensor,
        coord_mask: torch.Tensor,
        lap_raw: torch.Tensor | None = None,
        lap_eig_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        h = self.input_proj(x)
        h = h * mask.unsqueeze(-1).to(h.dtype)

        spatial_outputs = self.spatial_encoder(coords=coords, mask=mask, coord_mask=coord_mask)
        lgc_outputs = self.lgc(
            h=h,
            dist=spatial_outputs["dist"],
            sde=spatial_outputs["sde"],
            mask=mask,
            sde_mask=spatial_outputs["sde_mask"],
            return_knn=False,
        )
        h_lgc = lgc_outputs["h"]
        diagnostics: dict[str, float] = {}

        h_input = h_lgc
        if self.lap_pe is not None:
            lap_pe = self.lap_pe(
                ca_coords=coords if lap_raw is None else None,
                valid_mask=mask & coord_mask,
                raw_pe=lap_raw,
                eig_mask=lap_eig_mask,
            )
            scaled_lap = self.lap_pe.lap_alpha.to(lap_pe.dtype) * lap_pe
            h_input = h_lgc + scaled_lap
            valid = mask.bool().unsqueeze(-1)
            h_lgc_valid = h_lgc.masked_select(valid).float()
            lap_valid = lap_pe.masked_select(valid).float()
            scaled_valid = scaled_lap.masked_select(valid).float()
            h_norm = torch.linalg.norm(h_lgc_valid).clamp_min(1e-8)
            diagnostics = {
                "lap_alpha": self.lap_alpha_value(),
                "lap_pe_mean": float(lap_valid.mean().detach().cpu().item()) if lap_valid.numel() else 0.0,
                "lap_pe_std": float(lap_valid.std(unbiased=False).detach().cpu().item()) if lap_valid.numel() else 0.0,
                "h_lgc_mean": float(h_lgc_valid.mean().detach().cpu().item()) if h_lgc_valid.numel() else 0.0,
                "h_lgc_std": float(h_lgc_valid.std(unbiased=False).detach().cpu().item()) if h_lgc_valid.numel() else 0.0,
                "lap_to_lgc_norm_ratio": float((torch.linalg.norm(scaled_valid) / h_norm).detach().cpu().item())
                if scaled_valid.numel()
                else 0.0,
            }

        src_key_padding_mask = ~mask.bool()
        h_out = self.encoder(h_input, src_key_padding_mask=src_key_padding_mask)
        logits = self.classifier(h_out).squeeze(-1)
        if return_diagnostics:
            return {"logits": logits, "diagnostics": diagnostics, "h_lgc": h_lgc, "h_input": h_input}
        return logits
