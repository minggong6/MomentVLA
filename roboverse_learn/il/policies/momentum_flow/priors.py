"""Source priors for Momentum Memory Flow.

Unified interface:
    compute_source(action_hist, codec, training, source_sigma) -> dict
    with keys: C0, memory_feat (or None), rho (or None), v_mom (or None), e_t (or None).

Scope (smoke implementation): only MultiScaleEMAPrior (the main method) is
implemented here. GaussianPrior and MemoryConditionOnlyPrior are omitted.

- MultiScaleEMAPrior       : C0 = encode(a_t + rho*h*v_mom)        (history-as-source, main)
                              training: C0 += sigma*eps ; inference: no noise

LegendreActionCodec + MomentumMemory + the EMA/gate math are parameter-free and detached.
Spec section 3.3.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from roboverse_learn.il.policies.momentum_flow.momentum_memory import MomentumMemory


class Prior(nn.Module):
    """Base class for Momentum Memory Flow source priors."""

    def compute_source(self, action_hist, codec, training, source_sigma):
        raise NotImplementedError


class MultiScaleEMAPrior(Prior):
    """C0 = codec.encode(A_mom); A_mom(h) = a_t + rho * h * v_mom (h=1..H).

    Training adds sigma*eps to C0; inference does not.
    """

    def __init__(self, ema_betas=(0.3, 0.7, 0.9), v_weights=(0.5, 0.3, 0.2), gamma=2.0):
        super().__init__()
        self.memory = MomentumMemory(ema_betas=ema_betas, v_weights=v_weights, gamma=gamma)

    def compute_source(self, action_hist, codec, training, source_sigma):
        mem = self.memory(action_hist)
        a_t = mem["a_t"]  # (B, D)
        v_mom = mem["v_mom"]  # (B, D)
        rho = mem["rho"]  # (B,)
        B = action_hist.shape[0]
        H = codec.horizon
        h = torch.arange(1, H + 1, device=action_hist.device, dtype=action_hist.dtype).view(1, H, 1)
        A_mom = a_t.unsqueeze(1) + rho.view(B, 1, 1) * h * v_mom.unsqueeze(1)  # (B, H, D)
        C0 = codec.encode(A_mom)  # (B, K+1, D)
        if training and source_sigma > 0:
            C0 = C0 + source_sigma * torch.randn_like(C0)
        return {"C0": C0, "memory_feat": None, "rho": rho, "v_mom": v_mom, "e_t": mem["e_t"]}
