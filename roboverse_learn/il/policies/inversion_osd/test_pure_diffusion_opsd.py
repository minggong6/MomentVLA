"""Focused tests for pure DiffusionOPSD fixed-query training."""

import copy
import unittest

import torch
from torch import nn

from roboverse_learn.il.policies.inversion_osd.pure_diffusion_opsd_policy import (
    PureDiffusionOPSDFlowMatchingUnetImagePolicy,
)
from roboverse_learn.il.policies.inversion_osd.posttrain_pure_diffusion_opsd import _ema_update


class _LinearVelocity(nn.Module):
    def __init__(self, initial_scale: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, state, time, local_cond=None, global_cond=None):
        del time, local_cond, global_cond
        return self.scale * state


def _toy_policy():
    policy = object.__new__(PureDiffusionOPSDFlowMatchingUnetImagePolicy)
    nn.Module.__init__(policy)
    policy.model = _LinearVelocity(0.4)
    policy.horizon = 2
    policy.action_dim = 1
    policy.num_inference_steps = 2
    policy.opsd_query_points = "both"
    return policy


class PureDiffusionOPSDTest(unittest.TestCase):
    def test_behavior_states_are_detached_and_student_gets_gradient(self):
        policy = _toy_policy()
        behavior = copy.deepcopy(policy)
        behavior.requires_grad_(False)
        condition = torch.zeros(3, 1)
        teacher = _LinearVelocity(0.0)
        rollout = behavior.collect_behavior_rollout(condition)

        loss, diagnostics = policy.compute_behavior_loss(condition, teacher, rollout, teacher_solver_steps=4)
        loss.backward()

        self.assertIsNotNone(policy.model.scale.grad)
        self.assertIsNone(behavior.model.scale.grad)
        self.assertFalse(rollout["endpoint"].requires_grad)
        self.assertEqual(float(diagnostics["query_count"]), 4.0)

    def test_midpoint_query_mode(self):
        policy = _toy_policy()
        policy.opsd_query_points = "midpoint"
        condition = torch.zeros(2, 1)
        teacher = _LinearVelocity(0.0)
        rollout = policy.collect_behavior_rollout(condition)
        _, diagnostics = policy.compute_behavior_loss(condition, teacher, rollout, teacher_solver_steps=4)
        self.assertEqual(float(diagnostics["query_count"]), 2.0)

    def test_ema_update_interpolates_behavior_parameters(self):
        target = _LinearVelocity(0.0)
        source = _LinearVelocity(1.0)
        _ema_update(target, source, decay=0.75)
        torch.testing.assert_close(target.scale, torch.tensor(0.25))


if __name__ == "__main__":
    unittest.main()
