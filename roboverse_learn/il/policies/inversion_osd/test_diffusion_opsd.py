"""Focused tests for the DiffusionOPSD-style fixed-query training loop."""

import copy
import unittest

import torch
from torch import nn

from roboverse_learn.il.policies.inversion_osd.diffusion_opsd_policy import (
    DiffusionOPSDFlowMatchingUnetImagePolicy,
    bounded_privileged_velocity_target,
)
from roboverse_learn.il.policies.inversion_osd.posttrain_diffusion_opsd import _ema_update


class _LinearVelocity(nn.Module):
    def __init__(self, initial_scale: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, state, time, local_cond=None, global_cond=None):
        del time, local_cond, global_cond
        return self.scale * state


def _toy_policy():
    policy = object.__new__(DiffusionOPSDFlowMatchingUnetImagePolicy)
    nn.Module.__init__(policy)
    policy.source_model = _LinearVelocity(0.2)
    policy.model = _LinearVelocity(0.4)
    policy.horizon = 2
    policy.action_dim = 1
    policy.source_num_inference_steps = 1
    policy.num_inference_steps = 1
    policy.behavior_source = "learned"
    policy.correction_gain = 1.0
    policy.max_correction_norm = 0.25
    return policy


class DiffusionOPSDTest(unittest.TestCase):
    def test_privileged_correction_is_bounded(self):
        teacher = torch.zeros(3, 2, 1)
        state = torch.zeros_like(teacher)
        reference = torch.full_like(teacher, 10.0)
        target, raw, bounded = bounded_privileged_velocity_target(
            teacher,
            state,
            reference,
            correction_gain=1.0,
            max_correction_norm=0.5,
        )
        self.assertGreater(float(raw.reshape(3, -1).norm(dim=1).mean()), 0.5)
        self.assertLessEqual(float(bounded.reshape(3, -1).norm(dim=1).max()), 0.500001)
        self.assertLessEqual(float(target.reshape(3, -1).norm(dim=1).max()), 0.500001)

    def test_behavior_queries_are_detached_but_student_receives_gradients(self):
        policy = _toy_policy()
        condition = torch.zeros(3, 1)
        inverse_source = torch.ones(3, 2, 1)
        reference_endpoints = torch.ones(3, 2, 2, 1)
        reference_midpoints = torch.ones(3, 1, 2, 1)
        teacher = _LinearVelocity(0.0)
        behavior = copy.deepcopy(policy)
        behavior.requires_grad_(False)
        rollout = behavior.collect_behavior_rollout(condition)

        loss, _ = policy.compute_behavior_loss(
            condition,
            inverse_source,
            reference_endpoints,
            reference_midpoints,
            teacher,
            rollout,
        )
        loss.backward()

        self.assertIsNotNone(policy.model.scale.grad)
        self.assertIsNotNone(policy.source_model.scale.grad)
        self.assertIsNone(behavior.model.scale.grad)
        self.assertIsNone(behavior.source_model.scale.grad)
        self.assertFalse(rollout["source"].requires_grad)
        self.assertFalse(rollout["endpoint"].requires_grad)

    def test_ema_update_interpolates_behavior_parameters(self):
        target = _LinearVelocity(0.0)
        source = _LinearVelocity(1.0)
        _ema_update(target, source, decay=0.75)
        torch.testing.assert_close(target.scale, torch.tensor(0.25))


if __name__ == "__main__":
    unittest.main()
