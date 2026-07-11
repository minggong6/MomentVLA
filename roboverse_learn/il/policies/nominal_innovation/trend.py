"""
Nominal-to-Innovation Flow: TrendEstimator

Closed-form second-order weighted polynomial extrapolation of history states
into a nominal future trajectory (A_bar_plus). No learnable parameters.

Pipeline (spec section 3.1):
    1. Time anchors s_k = -(n-1-k)*dt  (k=0..n-1), ending at 0 (current frame).
    2. Weighted 2nd-order polyfit anchored at a_t:
       a(s) ~= a_t + s*v + 0.5*s^2*b,  weights w_k = exp(eta * s_k).
       Normal equations (2x2) solved with torch.linalg.solve, batched over (B, D).
       lambda_b L2-regularizes only the b coefficient; fallback to first-order on failure.
    3. Fit error e_t = mean_k |a_k - a_hat(s_k)|^2  (per-sample scalar).
    4. Credibility gate rho_t = clip(exp(-gamma * e_t), 0, 1).
    5. Extrapolation: a_bar_{t+h} = a_t + rho_t * (u_h * v + 0.5 * u_h^2 * b),  h=1..H.
    6. Per-batch percentile clipping of v_t and b_t (outlier guard).
    7. Output is .detach()'d (smoke option A: no gradient backflow).

All time-dependent constants (s, w, M_reg, u) are fixed buffers.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TrendEstimator(nn.Module):
    """Parameter-free second-order weighted extrapolator.

    Args:
        n_obs_steps: number of history frames H_in (default 8).
        future_horizon: number of future frames H to extrapolate (default 8).
        dt: normalized time step (default 1.0).
        eta: exponential weight decay rate; w_k = exp(eta * s_k).
        gamma: gating coefficient; rho_t = exp(-gamma * e_t).
        lambda_b: L2 regularizer on the 2nd-order coefficient b only.
        v_clip_percentile: upper percentile for clipping v_t across the batch (>=100 disables).
        b_clip_percentile: upper percentile for clipping b_t across the batch (>=100 disables).
        eps: numerical guard for the first-order fallback.
    """

    def __init__(
        self,
        n_obs_steps: int = 8,
        future_horizon: int = 8,
        dt: float = 1.0,
        eta: float = 1.0,
        gamma: float = 10.0,
        lambda_b: float = 1e-2,
        v_clip_percentile: float = 99.0,
        b_clip_percentile: float = 99.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.future_horizon = future_horizon
        self.dt = dt
        self.eta = eta
        self.gamma = gamma
        self.lambda_b = lambda_b
        self.v_clip_percentile = v_clip_percentile
        self.b_clip_percentile = b_clip_percentile
        self.eps = eps

        # --- Fixed (non-learnable) buffers ---
        # Time anchors s_k = -(n-1-k)*dt, k=0..n-1  =>  s in [-(n-1)*dt, 0]
        k = torch.arange(n_obs_steps, dtype=torch.float32)
        s = -(n_obs_steps - 1 - k) * dt  # (n,)
        self.register_buffer("s", s)

        # Exponential weights w_k = exp(eta * s_k); s_k <= 0  =>  w in (0, 1]
        w = torch.exp(eta * s)  # (n,)
        self.register_buffer("w", w)

        # Shared 2x2 normal-equation matrix M (same for all batch & dim).
        #   M = [[ Sw*s^2 ,        Sw*0.5*s^3 ],
        #        [ Sw*0.5*s^3,      Sw*0.25*s^4]]
        ws2 = torch.sum(w * s * s)
        ws3 = torch.sum(w * s * s * s)
        ws4 = torch.sum(w * s * s * s * s)
        M = torch.stack([
            torch.stack([ws2, 0.5 * ws3]),
            torch.stack([0.5 * ws3, 0.25 * ws4]),
        ])  # (2, 2)
        # Regularize the b coefficient (the [1,1] entry) only.
        M_reg = M.clone()
        M_reg[1, 1] = M_reg[1, 1] + lambda_b
        self.register_buffer("M_reg", M_reg)

        # Future time anchors u_h = h * dt, h = 1..H
        h = torch.arange(1, future_horizon + 1, dtype=torch.float32)
        u = h * dt  # (H,)
        self.register_buffer("u", u)

        # Last batch's gating stats, updated in forward (read by the policy for logging).
        self.rho: torch.Tensor | None = None   # (B,)
        self.error: torch.Tensor | None = None  # (B,)

    def forward(self, history_states: torch.Tensor) -> torch.Tensor:
        """Extrapolate a nominal future trajectory.

        Args:
            history_states: (B, n_obs_steps, D) normalized history states.

        Returns:
            (B, future_horizon, D) detached nominal future (A_bar_plus).
        """
        x = history_states.float()
        B, n, D = x.shape
        assert n == self.n_obs_steps, f"expected n_obs_steps={self.n_obs_steps}, got {n}"

        s = self.s  # (n,)
        w = self.w  # (n,)

        # Current state a_t = history[:, -1, :] is the s=0 anchor.
        a_t = x[:, -1:, :]  # (B, 1, D)
        da = x - a_t  # (B, n, D) = a_k - a_t

        # Data-dependent right-hand side of the normal equations.
        #   r_v = sum_k w*s*(a_k - a_t)        -> (B, D)
        #   r_b = sum_k w*0.5*s^2*(a_k - a_t)  -> (B, D)
        r_v = torch.sum((w * s).view(1, n, 1) * da, dim=1)  # (B, D)
        r_b = torch.sum((w * 0.5 * s * s).view(1, n, 1) * da, dim=1)  # (B, D)
        r = torch.stack([r_v, r_b], dim=-1)  # (B, D, 2)

        # Solve M_reg @ [v, b]^T = r. M_reg is (2,2) shared; broadcast to (B, D, 2, 2).
        M_b = self.M_reg.unsqueeze(0).unsqueeze(0).expand(B, D, 2, 2)  # (B, D, 2, 2)
        try:
            vb = torch.linalg.solve(M_b, r)  # (B, D, 2)
        except Exception:
            # Fallback to first-order (b = 0): v = r_v / M[0,0].
            v = r_v / (self.M_reg[0, 0] + self.eps)
            b = torch.zeros_like(v)
            vb = torch.stack([v, b], dim=-1)
        v_t = vb[..., 0]  # (B, D)
        b_t = vb[..., 1]  # (B, D)

        # Per-batch percentile clipping (outlier guard).
        v_t = self._percentile_clip(v_t, self.v_clip_percentile)
        b_t = self._percentile_clip(b_t, self.b_clip_percentile)

        # Reconstruct fitted trajectory at history anchors for the error estimate.
        # a_hat(s_k) = a_t + s_k*v + 0.5*s_k^2*b
        s_col = s.view(1, n, 1)  # (1, n, 1)
        a_hat = a_t + s_col * v_t.unsqueeze(1) + 0.5 * s_col * s_col * b_t.unsqueeze(1)  # (B, n, D)
        resid = x - a_hat  # (B, n, D)
        e_t = torch.mean(resid * resid, dim=(1, 2))  # (B,) per-sample MSE over frames & dims

        # Credibility gate.
        rho_t = torch.clamp(torch.exp(-self.gamma * e_t), 0.0, 1.0)  # (B,)

        # Second-order extrapolation to future anchors u_h.
        # a_bar_{t+h} = a_t + rho_t * (u_h*v + 0.5*u_h^2*b)
        u_col = self.u.view(1, -1, 1)  # (1, H, 1)
        nominal_future = a_t + rho_t.view(B, 1, 1) * (
            u_col * v_t.unsqueeze(1) + 0.5 * u_col * u_col * b_t.unsqueeze(1)
        )  # (B, H, D)

        # Stash gating stats for metric logging (caller reads .item()).
        self.rho = rho_t.detach()
        self.error = e_t.detach()

        # Detach: trend is a fixed pre-processing stage (smoke option A).
        return nominal_future.detach()

    @staticmethod
    def _percentile_clip(x: torch.Tensor, percentile: float) -> torch.Tensor:
        """Clamp x to its global [100-p, p] percentiles (p>=100 disables)."""
        if percentile >= 100.0:
            return x
        p_low = torch.tensor((100.0 - percentile) / 100.0, device=x.device)
        p_high = torch.tensor(percentile / 100.0, device=x.device)
        lo = torch.quantile(x.flatten(), p_low)
        hi = torch.quantile(x.flatten(), p_high)
        return torch.clamp(x, lo, hi)
