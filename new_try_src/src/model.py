"""Relation-disentangled Transformer on top of an LGC-compatible front end."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _normalize(x: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x / norm.clamp_min(eps), norm.squeeze(-1) > eps


def relative_position_bucket(relative: Tensor, num_buckets: int, max_distance: int) -> Tensor:
    """Signed T5-style buckets: exact nearby offsets, logarithmic distant offsets."""
    if num_buckets % 2:
        raise ValueError("num_buckets must be even for signed relative offsets")
    half = num_buckets // 2
    sign = (relative > 0).long()
    distance = relative.abs()
    exact = max(1, half // 2)
    is_small = distance < exact
    large = exact + (
        torch.log(distance.float().clamp_min(exact) / exact)
        / math.log(max_distance / exact)
        * (half - exact)
    ).long()
    large = large.clamp(max=half - 1)
    bucket = torch.where(is_small, distance, large)
    return bucket + sign * half


class PairGeometry(nn.Module):
    """Invariant C-alpha pair features: distance, local direction, orientation."""

    def __init__(self, num_rbf: int = 16, cutoff: float = 30.0, use_direction: bool = True):
        super().__init__()
        self.cutoff = float(cutoff)
        self.use_direction = use_direction
        centers = torch.linspace(0.0, cutoff, num_rbf)
        spacing = cutoff / max(num_rbf - 1, 1)
        self.register_buffer("centers", centers, persistent=False)
        self.gamma = 1.0 / max(spacing * spacing, 1e-6)
        self.feature_dim = num_rbf + 17  # RBF + 3+3 directions + 9 orientation + 2 validity flags

    @staticmethod
    def _frames(coords: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        """Construct a rotation-equivariant local C-alpha frame where possible."""
        bsz, length, _ = coords.shape
        prev = torch.zeros_like(coords)
        nxt = torch.zeros_like(coords)
        prev[:, 1:] = coords[:, :-1]
        nxt[:, :-1] = coords[:, 1:]
        prev_valid = torch.zeros_like(valid)
        next_valid = torch.zeros_like(valid)
        prev_valid[:, 1:] = valid[:, :-1]
        next_valid[:, :-1] = valid[:, 1:]
        backward, backward_ok = _normalize(coords - prev)
        forward, forward_ok = _normalize(nxt - coords)
        tangent, tangent_ok = _normalize(backward + forward)
        normal, normal_ok = _normalize(torch.cross(backward, forward, dim=-1))
        binormal, binormal_ok = _normalize(torch.cross(tangent, normal, dim=-1))
        frame_ok = valid & prev_valid & next_valid & backward_ok & forward_ok & tangent_ok & normal_ok & binormal_ok
        frame = torch.stack((tangent, binormal, normal), dim=-2)
        frame = frame * frame_ok[:, :, None, None].to(frame.dtype)
        return frame, frame_ok

    def forward(self, coords: Tensor, mask: Tensor, coord_mask: Tensor) -> Dict[str, Tensor]:
        valid = mask.bool() & coord_mask.bool()
        coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
        displacement = coords[:, None, :, :] - coords[:, :, None, :]  # x_j - x_i
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        pair_valid = valid[:, :, None] & valid[:, None, :]
        eye = torch.eye(coords.shape[1], device=coords.device, dtype=torch.bool)[None]
        geo_mask = pair_valid & ~eye & (distance <= self.cutoff) & (distance > 1e-8)
        rbf = torch.exp(-self.gamma * (distance.unsqueeze(-1) - self.centers).square())
        frame, frame_mask = self._frames(coords, valid)
        unit, _ = _normalize(displacement)
        direction_i = torch.einsum("biac,bijc->bija", frame, unit)
        # direction from j to i, expressed in frame j
        direction_j = torch.einsum("bjac,bijc->bija", frame, -unit)
        orientation = torch.einsum("biac,bjqc->bijaq", frame, frame).reshape(*distance.shape, 9)
        frame_pair = frame_mask[:, :, None] & frame_mask[:, None, :]
        flags = torch.stack((frame_mask[:, :, None].expand_as(distance), frame_mask[:, None, :].expand_as(distance)), dim=-1).float()
        if not self.use_direction:
            direction_i = torch.zeros_like(direction_i)
            direction_j = torch.zeros_like(direction_j)
            orientation = torch.zeros_like(orientation)
            flags = torch.zeros_like(flags)
        features = torch.cat((rbf, direction_i, direction_j, orientation, flags), dim=-1)
        features = features * geo_mask[:, :, :, None].to(features.dtype)
        return {"distance": distance, "geo_mask": geo_mask, "features": features, "frame_pair": frame_pair}


class LocalGeometricContext(nn.Module):
    """Distance-RBF kNN message passing, retained for a fair LGC comparison."""

    def __init__(self, hidden_dim: int, num_rbf: int, k_neighbors: int, dropout: float):
        super().__init__()
        self.k_neighbors = k_neighbors
        self.norm = nn.LayerNorm(hidden_dim)
        self.edge = nn.Sequential(nn.Linear(num_rbf, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.message = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: Tensor, distance: Tensor, rbf: Tensor, geo_mask: Tensor, mask: Tensor) -> Tensor:
        bsz, length, _ = h.shape
        k = min(self.k_neighbors, length)
        large = torch.finfo(distance.dtype).max / 16
        _, index = (distance.masked_fill(~geo_mask, large)).topk(k=k, dim=-1, largest=False)
        batch = torch.arange(bsz, device=h.device)[:, None, None].expand(bsz, length, k)
        source = torch.arange(length, device=h.device)[None, :, None].expand(bsz, length, k)
        neighbors = self.norm(h)[batch, index]
        edges = rbf[batch, source, index]
        neighbor_mask = geo_mask[batch, source, index]
        message = self.message(torch.cat((neighbors, self.edge(edges)), dim=-1))
        message = message * neighbor_mask[:, :, :, None].to(message.dtype)
        aggregate = message.sum(dim=2) / neighbor_mask.sum(dim=-1, keepdim=True).clamp_min(1).to(message.dtype)
        return (h + self.dropout(self.out(aggregate))) * mask[:, :, None].to(h.dtype)


class RelationAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, geo_dim: int, geo_hidden: int, pair_chunk_size: int, gradient_checkpointing: bool, num_buckets: int, max_relative_distance: int, dropout: float, mode: str):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if mode not in {"soft_specialized", "mixed", "no_sequence"}:
            raise ValueError(f"Unsupported attention mode: {mode}")
        self.num_heads, self.head_dim, self.mode = num_heads, hidden_dim // num_heads, mode
        self.num_buckets, self.max_relative_distance = num_buckets, max_relative_distance
        self.pair_chunk_size = pair_chunk_size
        self.gradient_checkpointing = gradient_checkpointing
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.sequence_bias = nn.Embedding(num_buckets, num_heads)
        self.geometry_bias = nn.Sequential(nn.Linear(geo_dim, geo_hidden), nn.GELU(), nn.Linear(geo_hidden, num_heads))
        self.head_relation_logits = nn.Parameter(torch.zeros(num_heads, 2))
        self.dropout = nn.Dropout(dropout)

    def _geometry_bias(self, features: Tensor) -> Tensor:
        """Project pair geometry in query chunks to cap transient activation memory."""
        chunks = []
        for start in range(0, features.shape[1], self.pair_chunk_size):
            part = features[:, start : start + self.pair_chunk_size]
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                part = checkpoint(self.geometry_bias, part, use_reentrant=False)
            else:
                part = self.geometry_bias(part)
            chunks.append(part)
        return torch.cat(chunks, dim=1)

    def forward(self, h: Tensor, geo: Dict[str, Tensor], mask: Tensor) -> tuple[Tensor, Tensor]:
        bsz, length, width = h.shape
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, length, self.num_heads, self.head_dim).transpose(1, 2)
        content = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        positions = torch.arange(length, device=h.device)
        rel = positions[None, :] - positions[:, None]
        buckets = relative_position_bucket(rel, self.num_buckets, self.max_relative_distance)
        seq_bias = self.sequence_bias(buckets).permute(2, 0, 1)[None]
        geo_bias = self._geometry_bias(geo["features"]).permute(0, 3, 1, 2)
        geo_bias = geo_bias * geo["geo_mask"][:, None].to(geo_bias.dtype)
        if self.mode == "soft_specialized":
            gate = self.head_relation_logits.softmax(dim=-1)
            bias = gate[:, 0][None, :, None, None] * seq_bias + gate[:, 1][None, :, None, None] * geo_bias
        elif self.mode == "mixed":
            gate = torch.full_like(self.head_relation_logits, 0.5)
            bias = seq_bias + geo_bias
        else:
            gate = torch.tensor([[0.0, 1.0]], device=h.device, dtype=h.dtype).expand(self.num_heads, -1)
            bias = geo_bias
        logits = content + bias
        logits = logits.masked_fill(~mask[:, None, None, :].bool(), torch.finfo(logits.dtype).min)
        weights = self.dropout(logits.softmax(dim=-1))
        output = torch.matmul(weights, v).transpose(1, 2).reshape(bsz, length, width)
        return self.out(output) * mask[:, :, None].to(h.dtype), gate


class RelationTransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int, geo_dim: int, geo_hidden: int, pair_chunk_size: int, gradient_checkpointing: bool, num_buckets: int, max_relative_distance: int, dropout: float, mode: str):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = RelationAttention(hidden_dim, num_heads, geo_dim, geo_hidden, pair_chunk_size, gradient_checkpointing, num_buckets, max_relative_distance, dropout, mode)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, hidden_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: Tensor, geo: Dict[str, Tensor], mask: Tensor) -> tuple[Tensor, Tensor]:
        update, gate = self.attn(self.norm1(h), geo, mask)
        h = h + self.dropout(update)
        h = h + self.dropout(self.ffn(self.norm2(h)))
        return h * mask[:, :, None].to(h.dtype), gate


class RelationDisentangledLGCTransformer(nn.Module):
    """Improved LGC+Transformer with explicit sequence and geometry relation biases."""

    def __init__(self, input_dim: int = 2560, hidden_dim: int = 256, num_layers: int = 4, num_heads: int = 8, ffn_dim: int = 1024, dropout: float = 0.1, num_rbf: int = 16, cutoff: float = 30.0, k_neighbors: int = 16, num_buckets: int = 32, max_relative_distance: int = 128, geo_hidden: int = 64, pair_chunk_size: int = 128, gradient_checkpointing: bool = True, mode: str = "soft_specialized", use_direction: bool = True, use_residue_gate: bool = True):
        super().__init__()
        self.mode, self.use_residue_gate = mode, use_residue_gate
        self.input_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.geometry = PairGeometry(num_rbf, cutoff, use_direction)
        self.lgc = LocalGeometricContext(hidden_dim, num_rbf, k_neighbors, dropout)
        self.blocks = nn.ModuleList([RelationTransformerBlock(hidden_dim, num_heads, ffn_dim, self.geometry.feature_dim, geo_hidden, pair_chunk_size, gradient_checkpointing, num_buckets, max_relative_distance, dropout, mode) for _ in range(num_layers)])
        self.residue_gate = nn.Sequential(nn.LayerNorm(2 * hidden_dim + 3), nn.Linear(2 * hidden_dim + 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.classifier = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))

    def forward(self, x: Tensor, coords: Tensor, mask: Tensor, coord_mask: Tensor, confidence: Optional[Tensor] = None, confidence_mask: Optional[Tensor] = None, return_aux: bool = False):
        h = self.input_proj(x) * mask[:, :, None].to(x.dtype)
        geo = self.geometry(coords, mask, coord_mask)
        rbf = geo["features"][..., : self.geometry.centers.numel()]
        h_lgc = self.lgc(h, geo["distance"], rbf, geo["geo_mask"], mask)
        h = h_lgc
        gates = []
        for block in self.blocks:
            h, gate = block(h, geo, mask)
            gates.append(gate)
        if confidence is None:
            confidence = torch.zeros_like(mask, dtype=h.dtype)
        if confidence_mask is None:
            confidence_mask = torch.zeros_like(mask, dtype=torch.bool)
        confidence = confidence.to(h.dtype) * confidence_mask.to(h.dtype)
        quality = torch.stack((coord_mask.to(h.dtype), confidence, confidence_mask.to(h.dtype)), dim=-1)
        residue_gate = torch.sigmoid(self.residue_gate(torch.cat((h, h_lgc, quality), dim=-1))).squeeze(-1)
        if self.use_residue_gate:
            h = residue_gate[:, :, None] * h + (1.0 - residue_gate[:, :, None]) * h_lgc
        h = h * mask[:, :, None].to(h.dtype)
        logits = self.classifier(h).squeeze(-1) * mask.to(h.dtype)
        if return_aux:
            return {"logits": logits, "head_gates": torch.stack(gates), "residue_gate": residue_gate, "geo_mask": geo["geo_mask"], "frame_pair": geo["frame_pair"]}
        return logits
