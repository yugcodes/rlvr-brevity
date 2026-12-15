"""Numerically stable log-softmax helper for on-policy RLVR updates."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def stable_log_softmax(logits: Tensor) -> Tensor:
    """Cliff-free log-softmax using softplus over non-max complement logits.

    Avoids evaluating log(1 + tiny) when a single logit dominates, preserving
    log p(max) = -softplus(logsumexp(diff_{v != max})) down to exponent underflow.
    """
    work = logits if logits.dtype == torch.float64 else logits.float()
    max_z, max_idx = work.max(dim=-1, keepdim=True)
    diff = work - max_z
    mask_max = torch.zeros_like(work, dtype=torch.bool).scatter_(-1, max_idx, True)
    lse_rest = torch.logsumexp(diff.masked_fill(mask_max, -torch.inf), dim=-1, keepdim=True)
    sp = F.softplus(lse_rest)
    return torch.where(mask_max, -sp.expand_as(diff), diff - sp)
