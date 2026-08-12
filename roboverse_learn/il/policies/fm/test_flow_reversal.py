"""Tests for raw action-space midpoint flow reversal."""

import torch

from roboverse_learn.il.policies.fm.eval_flow_reversal import midpoint_integrate


class ConstantVelocity(torch.nn.Module):
    def forward(self, sample, timestep, local_cond=None, global_cond=None):
        del timestep, local_cond, global_cond
        return torch.full_like(sample, 0.25)


class LinearVelocity(torch.nn.Module):
    def forward(self, sample, timestep, local_cond=None, global_cond=None):
        del timestep, local_cond, global_cond
        return 0.4 * sample


def test_constant_velocity_round_trip_is_exact():
    target = torch.randn(3, 16, 9)
    condition = torch.randn(3, 8)
    source = midpoint_integrate(ConstantVelocity(), target, condition, 6, reverse=True)
    reconstructed = midpoint_integrate(ConstantVelocity(), source, condition, 6)
    torch.testing.assert_close(reconstructed, target, atol=1e-6, rtol=1e-6)


def test_linear_velocity_round_trip_improves_with_more_steps():
    target = torch.randn(3, 16, 9)
    condition = torch.randn(3, 8)

    def cycle_error(steps):
        source = midpoint_integrate(LinearVelocity(), target, condition, steps, reverse=True)
        reconstructed = midpoint_integrate(LinearVelocity(), source, condition, steps)
        return torch.mean((reconstructed - target) ** 2)

    assert cycle_error(20) < cycle_error(2)
