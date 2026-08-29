"""Unit tests for solver-consistent flow inversion."""

import unittest

import torch

from roboverse_learn.il.policies.inversion_osd.flow_solver import (
    euler_rollout,
    invert_euler,
    invert_midpoint,
    midpoint_rollout,
)


class ConstantVelocity(torch.nn.Module):
    def forward(self, sample, timestep, condition):
        del timestep, condition
        return torch.full_like(sample, 0.25)


class ContractiveLinearVelocity(torch.nn.Module):
    def forward(self, sample, timestep, condition):
        del timestep, condition
        return 0.35 * sample


class FlowSolverTest(unittest.TestCase):
    def test_constant_velocity_round_trip_is_exact(self):
        source = torch.randn(8, 4)
        condition = torch.randn(8, 2)
        target = euler_rollout(ConstantVelocity(), source, condition, 6)
        recovered_source = invert_euler(ConstantVelocity(), target, condition, 6)
        torch.testing.assert_close(recovered_source, source, atol=1e-6, rtol=1e-6)

    def test_fixed_point_inverts_linear_euler_map(self):
        source = torch.randn(8, 4)
        condition = torch.randn(8, 2)
        model = ContractiveLinearVelocity()
        target = euler_rollout(model, source, condition, 4)
        recovered_source = invert_euler(model, target, condition, 4, fixed_point_iterations=16)
        torch.testing.assert_close(recovered_source, source, atol=1e-5, rtol=1e-5)

    def test_trajectory_has_num_steps_plus_one_states(self):
        source = torch.randn(3, 4)
        condition = torch.randn(3, 2)
        _, trajectory = euler_rollout(
            ConstantVelocity(),
            source,
            condition,
            5,
            return_trajectory=True,
        )
        self.assertEqual(len(trajectory), 6)

    def test_midpoint_fixed_point_inverts_discrete_map(self):
        source = torch.randn(8, 4)
        condition = torch.randn(8, 2)
        model = ContractiveLinearVelocity()
        target = midpoint_rollout(model, source, condition, 6)
        recovered_source = invert_midpoint(
            model,
            target,
            condition,
            6,
            fixed_point_iterations=16,
        )
        torch.testing.assert_close(recovered_source, source, atol=1e-5, rtol=1e-5)

    def test_midpoint_inverse_returns_source_to_target_trajectory(self):
        source = torch.randn(3, 4)
        condition = torch.randn(3, 2)
        model = ContractiveLinearVelocity()
        target = midpoint_rollout(model, source, condition, 5)
        recovered_source, trajectory = invert_midpoint(
            model,
            target,
            condition,
            5,
            fixed_point_iterations=16,
            return_trajectory=True,
        )
        self.assertEqual(len(trajectory), 6)
        torch.testing.assert_close(trajectory[0], recovered_source)
        torch.testing.assert_close(trajectory[-1], target)

    def test_reverse_midpoint_round_trip_for_constant_velocity(self):
        source = torch.randn(8, 4)
        condition = torch.randn(8, 2)
        target = midpoint_rollout(ConstantVelocity(), source, condition, 6)
        recovered_source = midpoint_rollout(
            ConstantVelocity(),
            target,
            condition,
            6,
            reverse=True,
        )
        torch.testing.assert_close(recovered_source, source, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
