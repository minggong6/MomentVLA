"""Focused numerical tests for deterministic flow reversal."""

import pytest
import torch
import torch.nn as nn

from roboverse_learn.il.utils.flow.flow_matchers import ConditionalFlowMatcher


class ConstantVelocity(nn.Module):
    def __init__(self, velocity: torch.Tensor):
        super().__init__()
        self.register_buffer("velocity", velocity)

    def forward(self, x, timestep, **kwargs):
        return self.velocity.expand_as(x)


class LinearVelocity(nn.Module):
    def forward(self, x, timestep, **kwargs):
        return x


def test_reverse_sample_exact_for_constant_velocity():
    matcher = ConditionalFlowMatcher(sigma=0.0, num_sampling_steps=8)
    model = ConstantVelocity(torch.tensor([0.25, -0.5]))
    source = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])

    target = matcher.sample(model, shape=source.shape, device=source.device, start=source)
    reconstructed_source = matcher.reverse_sample(model, start=target)

    assert torch.allclose(reconstructed_source, source, atol=1e-6)


def test_more_steps_reduce_forward_reverse_cycle_error():
    matcher = ConditionalFlowMatcher(sigma=0.0, num_sampling_steps=4)
    model = LinearVelocity()
    source = torch.tensor([[1.0, -2.0]])

    errors = []
    for num_steps in (4, 16, 64):
        target = matcher.sample(
            model,
            shape=source.shape,
            device=source.device,
            start=source,
            num_steps=num_steps,
        )
        reconstructed_source = matcher.reverse_sample(model, start=target, num_steps=num_steps)
        errors.append(torch.mean((reconstructed_source - source) ** 2).item())

    assert errors[2] < errors[1] < errors[0]


def test_reverse_sample_rejects_non_positive_steps():
    matcher = ConditionalFlowMatcher(sigma=0.0)
    with pytest.raises(ValueError, match="positive"):
        matcher.reverse_sample(LinearVelocity(), start=torch.zeros(1, 2), num_steps=0)
