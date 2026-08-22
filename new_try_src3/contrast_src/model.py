from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
ROOT_STR = str(ROOT)
sys.path = [path for path in sys.path if path != ROOT_STR]
sys.path.insert(0, ROOT_STR)

from src.models.lgc import LocalGeometricContext  # noqa: E402
from src.models.sde import SpatialDistanceEncoder  # noqa: E402


class RNAContrastiveProjection(nn.Module):
    """RNA 结合特异性投影头：只用于训练期对比学习，不参与最终分类预测。"""

    def __init__(
        self,
        hidden_dim: int = 512,
        projection_hidden_dim: int = 128,
        projection_dim: int = 64,
        dropout: float = 0.1,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.eps = eps
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, projection_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_hidden_dim, projection_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """将 Transformer residue hidden h 映射到 L2 normalized contrastive 表示 z。"""
        z = self.net(h)
        return F.normalize(z, p=2, dim=-1, eps=self.eps)


class ESM2LGCContrastiveTransformer(nn.Module):
    """保持原 ESM2 + LGC + Transformer backbone，只额外暴露 h 给对比学习。"""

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
        use_projection: bool = False,
        projection_hidden_dim: int = 128,
        projection_dim: int = 64,
        projection_dropout: float = 0.1,
    ):
        super().__init__()
        self.use_projection = use_projection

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

        if use_projection:
            self.projection_head = RNAContrastiveProjection(
                hidden_dim=hidden_dim,
                projection_hidden_dim=projection_hidden_dim,
                projection_dim=projection_dim,
                dropout=projection_dropout,
            )
        else:
            self.projection_head = None

    def project(self, h: torch.Tensor) -> torch.Tensor:
        """对采样后的 residue hidden 执行 projection；none 模式不会调用。"""
        if self.projection_head is None:
            raise RuntimeError("Projection head is disabled for contrastive_mode=none.")
        return self.projection_head(h)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        mask: torch.Tensor,
        coord_mask: torch.Tensor,
        return_hidden: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        # ESM2 预提取特征先投影到 d_model
        h = self.input_proj(x)
        h = h * mask.unsqueeze(-1).to(h.dtype)

        # 原始 SpatialDistanceEncoder + LGC，不改结构和输入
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

        # 原始标准 Transformer，不加入新的 attention bias / QKV / 位置编码
        src_key_padding_mask = ~mask.bool()
        h_final = self.encoder(h_lgc, src_key_padding_mask=src_key_padding_mask)

        # classifier 仍然直接使用 h_final，而不是 projection z
        logits = self.classifier(h_final).squeeze(-1)
        if return_hidden:
            return {"logits": logits, "h": h_final}
        return logits

