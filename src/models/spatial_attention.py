import math
from typing import Optional

import torch
import torch.nn as nn


class SpatialBiasAttention(nn.Module):
    """
    Spatial attention with additive attention bias.

    This is the lighter ablation version:

        score_ij = Q_i · K_j / sqrt(d) + bias(sde_ij)

    Input:
        h:        [B, L, D]
        sde:      [B, L, L, K]
        sde_mask: [B, L, L]
        mask:     [B, L]

    Output:
        out:      [B, L, D]
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        num_heads: int = 8,
        sde_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.sde_to_bias = nn.Sequential(
            nn.Linear(sde_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_heads),
        )

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        sde: torch.Tensor,
        sde_mask: torch.Tensor,
        mask: torch.Tensor,
        return_attn: bool = False,
    ):
        B, L, D = h.shape
        H = self.num_heads
        Dh = self.head_dim

        q = self.q_proj(h).view(B, L, H, Dh).transpose(1, 2)  # [B,H,L,Dh]
        k = self.k_proj(h).view(B, L, H, Dh).transpose(1, 2)
        v = self.v_proj(h).view(B, L, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [B,H,L,L]

        # SDE -> per-head bias
        bias = self.sde_to_bias(sde)  # [B,L,L,H]
        bias = bias * sde_mask.unsqueeze(-1).to(bias.dtype)
        bias = bias.permute(0, 3, 1, 2).contiguous()  # [B,H,L,L]

        scores = scores + bias

        key_mask = mask[:, None, None, :].bool()  # [B,1,1,L]
        scores = scores.masked_fill(~key_mask, -1e4)

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # [B,H,L,Dh]
        out = out.transpose(1, 2).contiguous().view(B, L, D)

        out = self.out_proj(out)
        out = self.out_dropout(out)

        out = out * mask.unsqueeze(-1).to(out.dtype)

        if return_attn:
            return out, attn

        return out


class SpatialKVAttention(nn.Module):
    """
    Spatial KV modulation attention.

    Full 3D-SRPE attention:

        delta_K_ij = MLP_K(sde_ij)
        delta_V_ij = MLP_V(sde_ij)

        K'_ij = K_j + delta_K_ij
        V'_ij = V_j + delta_V_ij

        score_ij = Q_i · K'_ij / sqrt(d)
        out_i    = sum_j softmax(score_ij) * V'_ij

    To reduce memory, query dimension is computed by chunks.
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        num_heads: int = 8,
        sde_dim: int = 16,
        dropout: float = 0.1,
        query_chunk_size: int = 128,
        modulate_key: bool = True,
        modulate_value: bool = True,
    ):
        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.sde_dim = sde_dim
        self.query_chunk_size = query_chunk_size
        self.modulate_key = modulate_key
        self.modulate_value = modulate_value

        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        if modulate_key:
            self.sde_to_delta_k = nn.Sequential(
                nn.Linear(sde_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.sde_to_delta_k = None

        if modulate_value:
            self.sde_to_delta_v = nn.Sequential(
                nn.Linear(sde_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.sde_to_delta_v = None

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def _reshape_delta(self, delta: torch.Tensor):
        """
        delta:
            [B, C, L, D]
        return:
            [B, H, C, L, Dh]
        """
        B, C, L, D = delta.shape
        H = self.num_heads
        Dh = self.head_dim

        delta = delta.view(B, C, L, H, Dh)
        delta = delta.permute(0, 3, 1, 2, 4).contiguous()

        return delta

    def forward(
        self,
        h: torch.Tensor,
        sde: torch.Tensor,
        sde_mask: torch.Tensor,
        mask: torch.Tensor,
        return_attn: bool = False,
    ):
        B, L, D = h.shape
        H = self.num_heads
        Dh = self.head_dim

        q = self.q_proj(h).view(B, L, H, Dh).transpose(1, 2)  # [B,H,L,Dh]
        k = self.k_proj(h).view(B, L, H, Dh).transpose(1, 2)  # [B,H,L,Dh]
        v = self.v_proj(h).view(B, L, H, Dh).transpose(1, 2)  # [B,H,L,Dh]

        key_mask = mask[:, None, None, :].bool()  # [B,1,1,L]

        outputs = []
        attn_outputs = [] if return_attn else None

        chunk_size = self.query_chunk_size

        for start in range(0, L, chunk_size):
            end = min(start + chunk_size, L)
            C = end - start

            q_chunk = q[:, :, start:end, :]  # [B,H,C,Dh]

            sde_chunk = sde[:, start:end, :, :]          # [B,C,L,K]
            sde_mask_chunk = sde_mask[:, start:end, :]   # [B,C,L]

            # Base K/V expanded to query-pair form.
            k_pair = k[:, :, None, :, :].expand(B, H, C, L, Dh)
            v_pair = v[:, :, None, :, :].expand(B, H, C, L, Dh)

            if self.modulate_key:
                delta_k = self.sde_to_delta_k(sde_chunk)  # [B,C,L,D]
                delta_k = delta_k * sde_mask_chunk.unsqueeze(-1).to(delta_k.dtype)
                delta_k = self._reshape_delta(delta_k)    # [B,H,C,L,Dh]
                k_pair = k_pair + delta_k

            if self.modulate_value:
                delta_v = self.sde_to_delta_v(sde_chunk)  # [B,C,L,D]
                delta_v = delta_v * sde_mask_chunk.unsqueeze(-1).to(delta_v.dtype)
                delta_v = self._reshape_delta(delta_v)    # [B,H,C,L,Dh]
                v_pair = v_pair + delta_v

            # score: [B,H,C,L]
            scores = (q_chunk.unsqueeze(3) * k_pair).sum(dim=-1) * self.scale

            scores = scores.masked_fill(~key_mask, -1e4)

            attn = torch.softmax(scores, dim=-1)
            attn = self.attn_dropout(attn)

            # out_chunk: [B,H,C,Dh]
            out_chunk = (attn.unsqueeze(-1) * v_pair).sum(dim=3)

            outputs.append(out_chunk)

            if return_attn:
                attn_outputs.append(attn.detach())

        out = torch.cat(outputs, dim=2)  # [B,H,L,Dh]
        out = out.transpose(1, 2).contiguous().view(B, L, D)

        out = self.out_proj(out)
        out = self.out_dropout(out)
        out = out * mask.unsqueeze(-1).to(out.dtype)

        if return_attn:
            attn_full = torch.cat(attn_outputs, dim=2)  # [B,H,L,L]
            return out, attn_full

        return out

class SparseSpatialKVAttention(nn.Module):
    """
    Sparse kNN spatial KV modulation attention.

    Difference from dense SpatialKVAttention:
        Dense KV:
            every i attends every j with spatial KV modulation.
            O(L^2 D)

        Sparse kNN-KV:
            every i only attends k nearest spatial neighbors.
            O(L k D)

    Input:
        h:        [B, L, D]
        dist:     [B, L, L]
        sde:      [B, L, L, K]
        sde_mask: [B, L, L]
        mask:     [B, L]

    Output:
        out:      [B, L, D]
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        num_heads: int = 8,
        sde_dim: int = 16,
        dropout: float = 0.1,
        k_neighbors: int = 32,
        modulate_key: bool = True,
        modulate_value: bool = True,
        include_self: bool = True,
    ):
        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.sde_dim = sde_dim
        self.k_neighbors = k_neighbors
        self.modulate_key = modulate_key
        self.modulate_value = modulate_value
        self.include_self = include_self

        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        if modulate_key:
            self.sde_to_delta_k = nn.Sequential(
                nn.Linear(sde_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.sde_to_delta_k = None

        if modulate_value:
            self.sde_to_delta_v = nn.Sequential(
                nn.Linear(sde_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.sde_to_delta_v = None

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def _reshape_delta(self, delta: torch.Tensor) -> torch.Tensor:
        """
        delta:
            [B, L, k, D]
        return:
            [B, H, L, k, Dh]
        """
        B, L, k, D = delta.shape
        H = self.num_heads
        Dh = self.head_dim

        delta = delta.view(B, L, k, H, Dh)
        delta = delta.permute(0, 3, 1, 2, 4).contiguous()

        return delta

    def _build_sparse_neighbors(
        self,
        dist: torch.Tensor,
        sde_mask: torch.Tensor,
        mask: torch.Tensor,
    ):
        """
        Build kNN indices from C-alpha distance.

        Returns:
            knn_idx:
                [B, L, k]
            knn_attn_mask:
                [B, L, k], valid attention neighbors.
            knn_mod_mask:
                [B, L, k], valid spatial modulation edges.
                Self edge is allowed for attention but not modulated.
        """
        B, L, _ = dist.shape
        device = dist.device

        # sde_mask excludes:
        #   padding pairs
        #   invalid coords
        #   self pairs
        #   distances >= cutoff
        candidate_mask = sde_mask.bool()

        if self.include_self:
            eye = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
            real_residue = mask.bool()
            self_mask = eye & real_residue[:, :, None] & real_residue[:, None, :]
            candidate_mask = candidate_mask | self_mask

        # Invalid candidates get very large distance.
        large_value = torch.finfo(dist.dtype).max / 10.0
        knn_dist = dist.masked_fill(~candidate_mask, large_value)

        k_eff = min(self.k_neighbors, L)

        _, knn_idx = torch.topk(
            knn_dist,
            k=k_eff,
            dim=-1,
            largest=False,
        )

        batch_idx = torch.arange(B, device=device)[:, None, None].expand(B, L, k_eff)
        query_idx = torch.arange(L, device=device)[None, :, None].expand(B, L, k_eff)

        # Valid for attention. Self edge may be valid.
        knn_attn_mask = candidate_mask[batch_idx, query_idx, knn_idx]

        # Valid for spatial modulation. Self edge remains False because sde_mask excludes self.
        knn_mod_mask = sde_mask.bool()[batch_idx, query_idx, knn_idx]

        return knn_idx, knn_attn_mask, knn_mod_mask

    def forward(
        self,
        h: torch.Tensor,
        dist: torch.Tensor,
        sde: torch.Tensor,
        sde_mask: torch.Tensor,
        mask: torch.Tensor,
        return_attn: bool = False,
    ):
        """
        Args:
            h:
                [B, L, D]
            dist:
                [B, L, L]
            sde:
                [B, L, L, K]
            sde_mask:
                [B, L, L]
            mask:
                [B, L]

        Returns:
            out:
                [B, L, D]
        """
        if dist is None:
            raise ValueError("SparseSpatialKVAttention requires dist.")

        B, L, D = h.shape
        H = self.num_heads
        Dh = self.head_dim

        q = self.q_proj(h).view(B, L, H, Dh).transpose(1, 2)  # [B,H,L,Dh]
        k = self.k_proj(h).view(B, L, H, Dh).transpose(1, 2)  # [B,H,L,Dh]
        v = self.v_proj(h).view(B, L, H, Dh).transpose(1, 2)  # [B,H,L,Dh]

        knn_idx, knn_attn_mask, knn_mod_mask = self._build_sparse_neighbors(
            dist=dist,
            sde_mask=sde_mask,
            mask=mask,
        )

        k_eff = knn_idx.shape[-1]
        device = h.device

        batch_idx = torch.arange(B, device=device)[:, None, None].expand(B, L, k_eff)
        query_idx = torch.arange(L, device=device)[None, :, None].expand(B, L, k_eff)

        # Gather K/V neighbors.
        # k_perm/v_perm: [B, L, H, Dh]
        k_perm = k.permute(0, 2, 1, 3).contiguous()
        v_perm = v.permute(0, 2, 1, 3).contiguous()

        # [B, L, k, H, Dh]
        k_neighbors = k_perm[batch_idx, knn_idx]
        v_neighbors = v_perm[batch_idx, knn_idx]

        # [B, H, L, k, Dh]
        k_neighbors = k_neighbors.permute(0, 3, 1, 2, 4).contiguous()
        v_neighbors = v_neighbors.permute(0, 3, 1, 2, 4).contiguous()

        # Gather edge SDE.
        # edge_sde: [B, L, k, K]
        edge_sde = sde[batch_idx, query_idx, knn_idx]

        # Spatial modulation only for non-self valid SDE edges.
        if self.modulate_key:
            delta_k = self.sde_to_delta_k(edge_sde)  # [B,L,k,D]
            delta_k = delta_k * knn_mod_mask.unsqueeze(-1).to(delta_k.dtype)
            delta_k = self._reshape_delta(delta_k)   # [B,H,L,k,Dh]
            k_neighbors = k_neighbors + delta_k

        if self.modulate_value:
            delta_v = self.sde_to_delta_v(edge_sde)  # [B,L,k,D]
            delta_v = delta_v * knn_mod_mask.unsqueeze(-1).to(delta_v.dtype)
            delta_v = self._reshape_delta(delta_v)   # [B,H,L,k,Dh]
            v_neighbors = v_neighbors + delta_v

        # Attention score over sparse neighbors.
        # q: [B,H,L,Dh]
        # k_neighbors: [B,H,L,k,Dh]
        scores = (q.unsqueeze(3) * k_neighbors).sum(dim=-1) * self.scale  # [B,H,L,k]

        scores = scores.masked_fill(~knn_attn_mask[:, None, :, :], -1e4)

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        # out: [B,H,L,Dh]
        out = (attn.unsqueeze(-1) * v_neighbors).sum(dim=3)

        out = out.transpose(1, 2).contiguous().view(B, L, D)

        out = self.out_proj(out)
        out = self.out_dropout(out)

        out = out * mask.unsqueeze(-1).to(out.dtype)

        if return_attn:
            return out, {
                "attn": attn,
                "knn_idx": knn_idx,
                "knn_attn_mask": knn_attn_mask,
                "knn_mod_mask": knn_mod_mask,
            }

        return out