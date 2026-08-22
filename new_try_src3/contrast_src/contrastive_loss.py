from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class ContrastiveSample:
    h: torch.Tensor
    labels: torch.Tensor
    sample_type: torch.Tensor
    stats: dict[str, Any]


class RNABindingSupConLoss(nn.Module):
    """RNA-binding supervised contrastive loss，仅以 binding residue 作为 anchor。"""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """计算 sampled pool 上的 SupCon；正样本不足时返回可反传的 0。"""
        if z.ndim != 2:
            raise ValueError(f"z 必须是 [N, D]，当前 {tuple(z.shape)}")
        labels = labels.float()
        positive = labels > 0.5
        if int(positive.sum().item()) < 2 or z.shape[0] < 2:
            return z.sum() * 0.0

        logits = torch.matmul(z, z.T) / self.temperature
        n = z.shape[0]
        self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
        logits = logits.masked_fill(self_mask, -torch.inf)

        # P(i)：同为 binding residue 且不是自己的样本
        pos_pair_mask = positive[:, None] & positive[None, :] & (~self_mask)
        anchor_mask = positive & (pos_pair_mask.sum(dim=1) > 0)
        if int(anchor_mask.sum().item()) == 0:
            return z.sum() * 0.0

        log_denom = torch.logsumexp(logits, dim=1)
        log_prob = logits - log_denom[:, None]
        pos_count = pos_pair_mask.sum(dim=1).clamp_min(1).to(z.dtype)
        loss_per_anchor = -(log_prob.masked_fill(~pos_pair_mask, 0.0).sum(dim=1) / pos_count)
        loss = loss_per_anchor[anchor_mask].mean()
        return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)


def _sample_indices(indices: torch.Tensor, count: int, generator: torch.Generator | None) -> torch.Tensor:
    if count <= 0 or indices.numel() == 0:
        return indices[:0]
    if indices.numel() <= count:
        return indices
    perm = torch.randperm(indices.numel(), generator=generator, device=indices.device)
    return indices[perm[:count]]


def sample_contrastive_residues(
    h: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    mode: str,
    generator: torch.Generator | None,
    max_positive_samples: int = 128,
    max_negative_samples: int = 256,
    max_contrastive_samples: int = 384,
    hard_negative_mask: torch.Tensor | None = None,
    easy_negative_mask: torch.Tensor | None = None,
    hard_negative_ratio: float = 0.5,
) -> ContrastiveSample | None:
    """从 batch 中采样 residue 子集，避免构造全量 N_all x N_all 相似度矩阵。"""
    if mode not in {"supcon", "hardneg"}:
        return None

    flat_h = h.reshape(-1, h.shape[-1])
    flat_y = labels.reshape(-1).float()
    flat_valid = valid_mask.reshape(-1).bool()
    pos_idx = torch.nonzero(flat_valid & (flat_y > 0.5), as_tuple=False).flatten()
    neg_idx = torch.nonzero(flat_valid & (flat_y <= 0.5), as_tuple=False).flatten()

    # batch-level positive pool；少于两个 positive 无法构造 SupCon positive pair
    if pos_idx.numel() < 2:
        return None

    pos_sample = _sample_indices(pos_idx, max_positive_samples, generator)
    neg_budget = min(max_negative_samples, max_contrastive_samples - int(pos_sample.numel()))

    if mode == "hardneg" and hard_negative_mask is not None and easy_negative_mask is not None:
        flat_hard = hard_negative_mask.reshape(-1).bool() & flat_valid & (flat_y <= 0.5)
        flat_easy = easy_negative_mask.reshape(-1).bool() & flat_valid & (flat_y <= 0.5)
        hard_idx = torch.nonzero(flat_hard, as_tuple=False).flatten()
        easy_idx = torch.nonzero(flat_easy, as_tuple=False).flatten()
        hard_target = int(round(neg_budget * hard_negative_ratio))
        easy_target = neg_budget - hard_target
        hard_sample = _sample_indices(hard_idx, hard_target, generator)
        easy_sample = _sample_indices(easy_idx, easy_target, generator)

        # 一类 negative 不足时，用另一类补齐；仍然不报错。
        shortfall = neg_budget - int(hard_sample.numel()) - int(easy_sample.numel())
        if shortfall > 0:
            selected = torch.cat([hard_sample, easy_sample])
            remaining = neg_idx[~torch.isin(neg_idx, selected)] if selected.numel() else neg_idx
            fill = _sample_indices(remaining, shortfall, generator)
        else:
            fill = neg_idx[:0]
        neg_sample = torch.cat([hard_sample, easy_sample, fill])
        sample_type = torch.cat(
            [
                torch.zeros_like(pos_sample),
                torch.ones_like(hard_sample),
                torch.full_like(easy_sample, 2),
                torch.full_like(fill, 3),
            ]
        )
        selected_idx = torch.cat([pos_sample, hard_sample, easy_sample, fill])
    else:
        neg_sample = _sample_indices(neg_idx, neg_budget, generator)
        selected_idx = torch.cat([pos_sample, neg_sample])
        sample_type = torch.cat([torch.zeros_like(pos_sample), torch.full_like(neg_sample, 3)])

    if selected_idx.numel() > max_contrastive_samples:
        selected_idx = _sample_indices(selected_idx, max_contrastive_samples, generator)
        sample_type = sample_type[: selected_idx.numel()]

    stats = {
        "positive_sample_count": int((flat_y[selected_idx] > 0.5).sum().item()),
        "negative_sample_count": int((flat_y[selected_idx] <= 0.5).sum().item()),
        "hard_negative_count": int((sample_type == 1).sum().item()),
        "easy_negative_count": int((sample_type == 2).sum().item()),
        "sampled_total": int(selected_idx.numel()),
    }
    return ContrastiveSample(
        h=flat_h[selected_idx],
        labels=flat_y[selected_idx],
        sample_type=sample_type.to(flat_h.device),
        stats=stats,
    )


def representation_diagnostics(z: torch.Tensor, labels: torch.Tensor, sample_type: torch.Tensor) -> dict[str, float]:
    """统计 positive-positive / positive-hard / positive-easy 平均 cosine similarity。"""
    labels = labels.float()
    pos = labels > 0.5
    hard = sample_type == 1
    easy = sample_type == 2
    sim = torch.matmul(z, z.T)

    def mean_pair(mask_a: torch.Tensor, mask_b: torch.Tensor, exclude_self: bool = False) -> float:
        pair = mask_a[:, None] & mask_b[None, :]
        if exclude_self and pair.shape[0] == pair.shape[1]:
            pair = pair & (~torch.eye(pair.shape[0], dtype=torch.bool, device=pair.device))
        if int(pair.sum().item()) == 0:
            return float("nan")
        return float(sim[pair].mean().detach().cpu().item())

    pp = mean_pair(pos, pos, exclude_self=True)
    ph = mean_pair(pos, hard, exclude_self=False)
    pe = mean_pair(pos, easy, exclude_self=False)
    return {
        "positive_positive_similarity": pp,
        "positive_hard_negative_similarity": ph,
        "positive_easy_negative_similarity": pe,
        "delta_hard": pp - ph if torch.isfinite(torch.tensor(pp)) and torch.isfinite(torch.tensor(ph)) else float("nan"),
    }

