"""Focused tests for inversion-privileged OPSD targets."""

import unittest

import torch
from torch import nn

from roboverse_learn.il.policies.inversion_osd.strict_opsd_policy import (
    StrictInversionOPSDFlowMatchingUnetImagePolicy,
    privileged_velocity_target,
)


class PrivilegedVelocityTargetTest(unittest.TestCase):
    def test_reference_state_preserves_teacher_velocity(self):
        teacher_velocity = torch.randn(3, 4, 2)
        state = torch.randn(3, 4, 2)

        target = privileged_velocity_target(teacher_velocity, state, state, correction_gain=1.0)

        torch.testing.assert_close(target, teacher_velocity)

    def test_correction_points_toward_reference(self):
        teacher_velocity = torch.zeros(2, 3, 1)
        state = torch.zeros(2, 3, 1)
        reference = torch.ones(2, 3, 1)

        target = privileged_velocity_target(teacher_velocity, state, reference, correction_gain=0.25)

        torch.testing.assert_close(target, torch.full_like(target, 0.25))


class _LinearVelocity(nn.Module):
    """Small velocity field used to expose sampler-to-source gradients."""

    def __init__(self, initial_scale: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, state, time, local_cond=None, global_cond=None):
        del time, local_cond, global_cond
        return self.scale * state


class JointSamplerGradientTest(unittest.TestCase):
    def test_joint_opsd_keeps_gradient_through_source_sampler(self):
        policy = object.__new__(StrictInversionOPSDFlowMatchingUnetImagePolicy)
        nn.Module.__init__(policy)
        policy.source_model = _LinearVelocity(initial_scale=0.4)
        policy.model = _LinearVelocity(initial_scale=0.7)
        policy.horizon = 2
        policy.action_dim = 1
        policy.source_num_inference_steps = 1
        policy.num_inference_steps = 1
        policy.inference_source = "learned"
        policy.correction_gain = 0.0

        condition = torch.zeros(3, 1)
        source, _ = policy._rollout_source(condition, learned=True)
        reference_endpoints = torch.zeros(3, 2, 2, 1)
        reference_midpoints = torch.zeros(3, 1, 2, 1)
        teacher = _LinearVelocity(initial_scale=0.0)

        loss, _ = policy._opsd_loss(
            condition,
            reference_endpoints,
            reference_midpoints,
            teacher,
            learned_source=True,
            behavior_source=source,
            differentiable_sampler=True,
        )
        loss.backward()

        source_grad = policy.source_model.scale.grad
        self.assertIsNotNone(source_grad)
        self.assertGreater(float(source_grad.abs()), 1.0e-8)


if __name__ == "__main__":
    unittest.main()
