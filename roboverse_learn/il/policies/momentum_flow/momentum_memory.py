"""MomentumMemory: multi-scale EMA velocity estimate + credibility gate.

No learnable parameters. Output is detached (fixed pre-processing, per the v1
design decision — same as NominalInnovation smoke option A).

Spec: docs/design/momentum_memory_flow_v1_spec.md section 3.2.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MomentumMemory(nn.Module):
    """Multi-scale EMA momentum memory with a constant-velocity credibility gate.

    Args:
        ema_betas: EMA smoothing factors [fast, mid, slow] (default [0.3, 0.7, 0.9]).
        v_weights: fusion weights for [fast, mid, slow] (default [0.5, 0.3, 0.2]).
        gamma: gating coefficient; rho = clip(exp(-gamma * e_t), 0.1, 1.0) (default 2.0).
        dt: normalized time step (default 1.0).
    """

    def __init__(
        self,
        ema_betas=(0.3, 0.7, 0.9),
        v_weights=(0.5, 0.3, 0.2),
        gamma: float = 2.0,
        dt: float = 1.0,
    ):
        super().__init__()
        self.ema_betas = list(ema_betas)
        self.v_weights = list(v_weights)
        self.gamma = gamma
        self.dt = dt
        betas = torch.tensor(self.ema_betas, dtype=torch.float32)  # (S,)
        weights = torch.tensor(self.v_weights, dtype=torch.float32)  # (S,)
        self.register_buffer("betas", betas)
        self.register_buffer("weights", weights)

    def forward(self, action_hist: torch.Tensor) -> dict:
        """Compute the momentum memory state.

        Args:
            action_hist: (B, T, D) executed action history (already normalized).

        Returns:
            dict of detached tensors: a_t, v_mom, u_fast, u_mid, u_slow, rho, e_t.
        """
        x = action_hist.float()
        B, T, D = x.shape
        S = self.betas.shape[0]  # number of scales (3)

        # Deltas d_t = a_t - a_{t-1}, t=1..T-1.  (B, T-1, D)
        deltas = x[:, 1:, :] - x[:, :-1, :]

        # Multi-scale EMA unroll over the time axis:
        #   u^{(i)}_t = beta_i u^{(i)}_{t-1} + (1-beta_i) d_t,  u^{(i)}_0 = 0.
        u = torch.zeros(B, S, D, device=x.device, dtype=x.dtype)  # (B, S, D)
        b = self.betas.view(1, S, 1)  # (1, S, 1)
        for t in range(T - 1):
            d = deltas[:, t, :].unsqueeze(1)  # (B, 1, D)
            u = b * u + (1.0 - b) * d  # (B, S, D)

        # Fuse velocities: v_mom = sum_i w_i u^{(i)} / dt.  (B, D)
        v_mom = (self.weights.view(1, S, 1) * u).sum(dim=1) / self.dt

        # Constant-velocity replay error from the current frame a_t backward.
        a_t = x[:, -1, :]  # (B, D)
        k = torch.arange(T, device=x.device, dtype=x.dtype)
        s = -(T - 1 - k)  # (T,), s[-1] = 0 (current frame)
        a_hat = a_t.unsqueeze(1) + s.view(1, T, 1) * v_mom.unsqueeze(1)  # (B, T, D)
        resid = x - a_hat  # (B, T, D)
        e_t = torch.mean(resid * resid, dim=(1, 2))  # (B,)

        # Credibility gate.
        rho = torch.clamp(torch.exp(-self.gamma * e_t), 0.1, 1.0)  # (B,)

        return {
            "a_t": a_t.detach(),
            "v_mom": v_mom.detach(),
            "u_fast": u[:, 0, :].detach(),
            "u_mid": u[:, 1, :].detach(),
            "u_slow": u[:, 2, :].detach(),
            "rho": rho.detach(),
            "e_t": e_t.detach(),
        }
