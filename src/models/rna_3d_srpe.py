import torch
import torch.nn as nn

from src.models.sde import SpatialDistanceEncoder
from src.models.lgc import LocalGeometricContext
from src.models.spatial_transformer import SpatialTransformerBlock


class RNA3DSRPEModel(nn.Module):
    """
    Full RNA-3D-SRPE model:

        ESM2 embedding
        -> Linear projection
        -> SDE from ESM3 C-alpha coordinates
        -> optional LGC
        -> Spatial Transformer Blocks
        -> residue classifier

    Input:
        x:          [B, L, 2560]
        coords:     [B, L, 3]
        mask:       [B, L]
        coord_mask: [B, L]

    Output:
        logits:     [B, L]
    """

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
        use_lgc: bool = True,
        k_neighbors: int = 16,
        attention_type: str = "kv",
        query_chunk_size: int = 128,
        sparse_k_neighbors: int = 32,
        modulate_key: bool = True,
        modulate_value: bool = True,
    ):
        super().__init__()

        self.use_lgc = use_lgc
        self.attention_type = attention_type

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.spatial_encoder = SpatialDistanceEncoder(
            num_basis=sde_dim,
            cutoff=cutoff,
        )

        if use_lgc:
            self.lgc = LocalGeometricContext(
                hidden_dim=hidden_dim,
                sde_dim=sde_dim,
                k_neighbors=k_neighbors,
                dropout=dropout,
            )
        else:
            self.lgc = None

        self.blocks = nn.ModuleList([
            SpatialTransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                sde_dim=sde_dim,
                dropout=dropout,
                attention_type=attention_type,
                query_chunk_size=query_chunk_size,
                sparse_k_neighbors=sparse_k_neighbors,
                modulate_key=modulate_key,
                modulate_value=modulate_value,
            )
            for _ in range(num_layers)
        ])

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        mask: torch.Tensor,
        coord_mask: torch.Tensor,
        return_aux: bool = False,
    ):
        h = self.input_proj(x)
        h = h * mask.unsqueeze(-1).to(h.dtype)

        spatial_outputs = self.spatial_encoder(
            coords=coords,
            mask=mask,
            coord_mask=coord_mask,
        )

        dist = spatial_outputs["dist"]
        sde = spatial_outputs["sde"]
        sde_mask = spatial_outputs["sde_mask"]

        if self.use_lgc:
            lgc_outputs = self.lgc(
                h=h,
                dist=spatial_outputs["dist"],
                sde=sde,
                mask=mask,
                sde_mask=sde_mask,
                return_knn=False,
            )
            h = lgc_outputs["h"]

        for block in self.blocks:
            h = block(
                h=h,
                sde=sde,
                sde_mask=sde_mask,
                mask=mask,
                dist=dist,
            )

        logits = self.classifier(h).squeeze(-1)
        logits = logits * mask.to(logits.dtype)

        if return_aux:
            return {
                "logits": logits,
                "dist": spatial_outputs["dist"],
                "sde": sde,
                "sde_mask": sde_mask,
                "h": h,
            }

        return logits