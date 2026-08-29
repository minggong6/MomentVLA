"""Observation-conditioned source distribution for action-space flow policies."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import nn


class ConditionalGaussianTrajectorySource(nn.Module):
    """Predict a diagonal Gaussian over a normalized action trajectory.

    The final layer is zero initialized, so a newly created source is exactly a
    standard normal. This makes checkpoint conversion behavior-preserving before
    source post-training starts.
    """

    def __init__(
        self,
        condition_dim: int,
        horizon: int,
        action_dim: int,
        hidden_dim: int = 512,
        min_log_std: float = -4.0,
        max_log_std: float = 1.5,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        output_dim = 2 * horizon * action_dim
        self.network = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        final_layer = self.network[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def distribution_parameters(self, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        parameters = self.network(condition)
        mean_flat, raw_log_std_flat = parameters.chunk(2, dim=-1)
        shape = (condition.shape[0], self.horizon, self.action_dim)
        mean = mean_flat.reshape(shape)
        log_std = raw_log_std_flat.reshape(shape).clamp(self.min_log_std, self.max_log_std)
        return mean, log_std

    def sample(
        self,
        condition: torch.Tensor,
        *,
        generator: Optional[torch.Generator] = None,
        temperature: float = 1.0,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {temperature}")
        mean, log_std = self.distribution_parameters(condition)
        if deterministic or temperature == 0.0:
            return mean
        noise = torch.randn(
            mean.shape,
            device=mean.device,
            dtype=mean.dtype,
            generator=generator,
        )
        return mean + temperature * log_std.exp() * noise

    def nll(self, condition: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mean, log_std = self.distribution_parameters(condition)
        standardized = (target - mean) * torch.exp(-log_std)
        elementwise = 0.5 * standardized.square() + log_std + 0.5 * math.log(2.0 * math.pi)
        return elementwise.mean()

    def kl_to_standard_normal(self, condition: torch.Tensor) -> torch.Tensor:
        mean, log_std = self.distribution_parameters(condition)
        variance = torch.exp(2.0 * log_std)
        return 0.5 * (mean.square() + variance - 1.0 - 2.0 * log_std).mean()


class ResidualTrajectorySource(nn.Module):
    """Conditionally transport Gaussian noise with a bounded residual.

    Unlike a diagonal Gaussian head, the residual depends on the sampled noise
    itself.  The resulting implicit distribution can therefore warp different
    noise regions differently instead of describing every condition with one
    affine Gaussian.  The final layer is zero initialized, making a newly
    constructed module exactly behavior preserving: ``forward(c, eps) == eps``.
    """

    def __init__(
        self,
        condition_dim: int,
        horizon: int,
        action_dim: int,
        hidden_dim: int = 512,
        residual_scale: float = 0.5,
    ) -> None:
        super().__init__()
        if residual_scale < 0.0:
            raise ValueError(f"residual_scale must be non-negative, got {residual_scale}")
        self.horizon = horizon
        self.action_dim = action_dim
        self.residual_scale = residual_scale
        trajectory_dim = horizon * action_dim
        self.condition_encoder = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
        )
        self.noise_encoder = nn.Sequential(
            nn.LayerNorm(trajectory_dim),
            nn.Linear(trajectory_dim, hidden_dim),
        )
        self.residual_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, trajectory_dim),
        )
        final_layer = self.residual_head[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def residual(self, condition: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        expected_shape = (condition.shape[0], self.horizon, self.action_dim)
        if noise.shape != expected_shape:
            raise ValueError(f"noise shape must be {expected_shape}, got {tuple(noise.shape)}")
        noise_flat = noise.reshape(condition.shape[0], -1)
        hidden = self.condition_encoder(condition) + self.noise_encoder(noise_flat)
        delta = self.residual_head(hidden).reshape(expected_shape)
        return self.residual_scale * torch.tanh(delta)

    def forward(self, condition: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return noise + self.residual(condition, noise)
