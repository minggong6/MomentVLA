"""Tests for the conditional trajectory source."""

import unittest

import torch

from roboverse_learn.il.policies.inversion_osd.source_model import ConditionalGaussianTrajectorySource


class ConditionalTrajectorySourceTest(unittest.TestCase):
    def setUp(self):
        self.source = ConditionalGaussianTrajectorySource(
            condition_dim=6,
            horizon=8,
            action_dim=9,
            hidden_dim=32,
        )
        self.condition = torch.randn(4, 6)

    def test_zero_initialization_is_standard_normal(self):
        mean, log_std = self.source.distribution_parameters(self.condition)
        torch.testing.assert_close(mean, torch.zeros_like(mean))
        torch.testing.assert_close(log_std, torch.zeros_like(log_std))
        torch.testing.assert_close(
            self.source.kl_to_standard_normal(self.condition),
            torch.tensor(0.0),
        )

    def test_output_matches_action_trajectory_shape(self):
        sample = self.source.sample(self.condition)
        self.assertEqual(sample.shape, (4, 8, 9))

    def test_deterministic_sample_returns_mean(self):
        mean, _ = self.source.distribution_parameters(self.condition)
        sample = self.source.sample(self.condition, deterministic=True)
        torch.testing.assert_close(sample, mean)

    def test_negative_temperature_is_rejected(self):
        with self.assertRaises(ValueError):
            self.source.sample(self.condition, temperature=-0.1)


if __name__ == "__main__":
    unittest.main()
