import math

import torch
import torch.nn as nn
'''
Baseline 1: ESM2 + MLP
Baseline 2: ESM2 + Transformer
ESM2 + MLP:
  每个残基独立分类，不额外建模残基间关系。

ESM2 + Transformer:
  在 ESM2 表征基础上继续建模残基间依赖关系，但不使用空间坐标。
  这样后面加入 3D-SRPE 时，就可以比较：
    纯 ESM2 特征性能
    vs
    纯 Transformer 残基交互性能
    vs
    加入空间位置编码后的性能
'''

class SinusoidalPositionalEncoding(nn.Module):
    """
    Optional 1D sinusoidal positional encoding.

    For Stage 2, default is not to use it because ESM2 embeddings already
    contain sequence-context information. But this module is kept for ablation.
    """

    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)

        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        """
        L = x.size(1)
        return x + self.pe[:, :L, :]


class ESM2MLPBaseline(nn.Module):
    """
    Residue-wise baseline:
        ESM2 embedding -> Linear -> MLP -> logit

    This model does not model residue-residue interaction.
    """

    def __init__(
        self,
        input_dim: int = 2560,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x:    [B, L, 2560]
        mask: [B, L]

        return:
            logits: [B, L]
        """
        h = self.input_proj(x)
        logits = self.classifier(h).squeeze(-1)
        return logits


class ESM2TransformerBaseline(nn.Module):
    """
    Pure sequence baseline:
        ESM2 embedding -> Linear projection -> TransformerEncoder -> MLP

    No 3D-SRPE, no SDE, no LGC, no coordinate information.
    """

    def __init__(
        self,
        input_dim: int = 2560,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
        use_seq_pos: bool = False,
        max_len: int = 4096,
    ):
        super().__init__()

        self.use_seq_pos = use_seq_pos

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if use_seq_pos:
            self.pos_encoder = SinusoidalPositionalEncoding(
                d_model=hidden_dim,
                max_len=max_len,
            )
        else:
            self.pos_encoder = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x:    [B, L, 2560]
        mask: [B, L], True for valid residues

        return:
            logits: [B, L]
        """
        h = self.input_proj(x)

        if self.pos_encoder is not None:
            h = self.pos_encoder(h)

        src_key_padding_mask = None
        if mask is not None:
            src_key_padding_mask = ~mask.bool()

        h = self.encoder(
            h,
            src_key_padding_mask=src_key_padding_mask,
        )

        logits = self.classifier(h).squeeze(-1)
        return logits