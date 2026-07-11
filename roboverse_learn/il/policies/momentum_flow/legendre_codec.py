"""LegendreActionCodec: project action trajectories to/from Legendre coefficient space.

No learnable parameters (pure buffers). Used by Momentum Memory Flow to run flow
matching in the compact coefficient space (K+1 coefficients per action dim) instead
of the raw H-frame action space.

Spec: docs/design/momentum_memory_flow_v1_spec.md section 3.1.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LegendreActionCodec(nn.Module):
    """Parameter-free Legendre basis projection codec.

    Args:
        horizon: number of action frames H (default 8).
        K: Legendre polynomial order, yielding K+1 coefficients (default 6 -> 7).
        lam: Tikhonov regularizer on the projection matrix (default 1e-4).
    """

    def __init__(self, horizon: int = 8, K: int = 6, lam: float = 1e-4):
        super().__init__()
        self.horizon = horizon
        self.K = K
        self.lam = lam

        H = horizon
        # Sample points s_h = 2*h/(H-1) - 1 in [-1, 1], h=0..H-1.
        h = torch.arange(H, dtype=torch.float32)
        s = 2.0 * h / (H - 1) - 1.0  # (H,)
        # Basis matrix S[h, k] = P_k(s_h), k=0..K, via Legendre recurrence:
        #   P_0(x)=1, P_1(x)=x, (n+1) P_{n+1}(x) = (2n+1) x P_n(x) - n P_{n-1}(x).
        S = torch.zeros(H, K + 1, dtype=torch.float32)
        S[:, 0] = 1.0
        if K >= 1:
            S[:, 1] = s
        for n in range(1, K):
            S[:, n + 1] = ((2 * n + 1) * s * S[:, n] - n * S[:, n - 1]) / (n + 1)
        self.register_buffer("S", S)  # (H, K+1)

        # Projector P = (S^T S + lam I)^{-1} S^T  ->  (K+1, H).
        StS = S.t() @ S  # (K+1, K+1)
        StS_reg = StS + lam * torch.eye(K + 1, dtype=torch.float32)
        P = torch.linalg.solve(StS_reg, S.t())  # (K+1, H)
        self.register_buffer("P", P)

    def encode(self, A: torch.Tensor) -> torch.Tensor:
        """A (B, H, D) -> C (B, K+1, D): C = P @ A over the time axis."""
        return torch.einsum("kh,bhd->bkd", self.P, A)

    def decode(self, C: torch.Tensor) -> torch.Tensor:
        """C (B, K+1, D) -> A (B, H, D): A = S @ C over the coefficient axis."""
        return torch.einsum("hk,bkd->bhd", self.S, C)

    def flatten(self, C: torch.Tensor) -> torch.Tensor:
        """C (B, K+1, D) -> (B, (K+1)*D)."""
        return C.reshape(C.shape[0], -1)

    def unflatten(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, (K+1)*D) -> (B, K+1, D); D inferred as x.shape[-1] // (K+1)."""
        B = x.shape[0]
        D = x.shape[-1] // (self.K + 1)
        return x.reshape(B, self.K + 1, D)
