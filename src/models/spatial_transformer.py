import torch
import torch.nn as nn

# from src.models.spatial_attention import SpatialBiasAttention, SpatialKVAttention
from src.models.spatial_attention import (
    SpatialBiasAttention,
    SpatialKVAttention,
    SparseSpatialKVAttention,
)

class FeedForward(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 512,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# class SpatialTransformerBlock(nn.Module):
#     """
#     Pre-LN Spatial Transformer Block.

#         h = h + SpatialAttention(LN(h), sde)
#         h = h + FFN(LN(h))
#     """

#     def __init__(
#         self,
#         hidden_dim: int = 512,
#         num_heads: int = 8,
#         ffn_dim: int = 2048,
#         sde_dim: int = 16,
#         dropout: float = 0.1,
#         attention_type: str = "kv",
#         query_chunk_size: int = 128,
#         modulate_key: bool = True,
#         modulate_value: bool = True,
#     ):
#         super().__init__()

#         self.attention_type = attention_type

#         self.norm1 = nn.LayerNorm(hidden_dim)
#         self.norm2 = nn.LayerNorm(hidden_dim)

#         if attention_type == "bias":
#             self.attn = SpatialBiasAttention(
#                 hidden_dim=hidden_dim,
#                 num_heads=num_heads,
#                 sde_dim=sde_dim,
#                 dropout=dropout,
#             )
#         elif attention_type == "kv":
#             self.attn = SpatialKVAttention(
#                 hidden_dim=hidden_dim,
#                 num_heads=num_heads,
#                 sde_dim=sde_dim,
#                 dropout=dropout,
#                 query_chunk_size=query_chunk_size,
#                 modulate_key=modulate_key,
#                 modulate_value=modulate_value,
#             )
#         else:
#             raise ValueError(f"Unknown attention_type: {attention_type}")

#         self.ffn = FeedForward(
#             hidden_dim=hidden_dim,
#             ffn_dim=ffn_dim,
#             dropout=dropout,
#         )

#     def forward(
#         self,
#         h: torch.Tensor,
#         sde: torch.Tensor,
#         sde_mask: torch.Tensor,
#         mask: torch.Tensor,
#     ) -> torch.Tensor:
#         h_norm = self.norm1(h)

#         attn_out = self.attn(
#             h=h_norm,
#             sde=sde,
#             sde_mask=sde_mask,
#             mask=mask,
#         )

#         h = h + attn_out
#         h = h * mask.unsqueeze(-1).to(h.dtype)

#         ffn_out = self.ffn(self.norm2(h))
#         h = h + ffn_out
#         h = h * mask.unsqueeze(-1).to(h.dtype)

#         return h


class SpatialTransformerBlock(nn.Module):
    """
    Pre-LN Spatial Transformer Block.

        h = h + SpatialAttention(LN(h), spatial features)
        h = h + FFN(LN(h))
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        sde_dim: int = 16,
        dropout: float = 0.1,
        attention_type: str = "sparse_kv",
        query_chunk_size: int = 128,
        sparse_k_neighbors: int = 32,
        modulate_key: bool = True,
        modulate_value: bool = True,
    ):
        super().__init__()

        self.attention_type = attention_type

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        if attention_type == "bias":
            self.attn = SpatialBiasAttention(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                sde_dim=sde_dim,
                dropout=dropout,
            )

        elif attention_type == "kv":
            # Dense full-pair KV. Not recommended for long sequences.
            self.attn = SpatialKVAttention(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                sde_dim=sde_dim,
                dropout=dropout,
                query_chunk_size=query_chunk_size,
                modulate_key=modulate_key,
                modulate_value=modulate_value,
            )

        elif attention_type == "sparse_kv":
            # New recommended version.
            self.attn = SparseSpatialKVAttention(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                sde_dim=sde_dim,
                dropout=dropout,
                k_neighbors=sparse_k_neighbors,
                modulate_key=modulate_key,
                modulate_value=modulate_value,
                include_self=True,
            )

        else:
            raise ValueError(f"Unknown attention_type: {attention_type}")

        self.ffn = FeedForward(
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

    def forward(
        self,
        h: torch.Tensor,
        sde: torch.Tensor,
        sde_mask: torch.Tensor,
        mask: torch.Tensor,
        dist: torch.Tensor = None,
    ) -> torch.Tensor:
        h_norm = self.norm1(h)

        if self.attention_type == "sparse_kv":
            attn_out = self.attn(
                h=h_norm,
                dist=dist,
                sde=sde,
                sde_mask=sde_mask,
                mask=mask,
            )
        else:
            attn_out = self.attn(
                h=h_norm,
                sde=sde,
                sde_mask=sde_mask,
                mask=mask,
            )

        h = h + attn_out
        h = h * mask.unsqueeze(-1).to(h.dtype)

        ffn_out = self.ffn(self.norm2(h))
        h = h + ffn_out
        h = h * mask.unsqueeze(-1).to(h.dtype)

        return h