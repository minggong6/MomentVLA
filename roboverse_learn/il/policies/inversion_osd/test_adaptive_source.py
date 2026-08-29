"""Tests for the residual adaptive source."""

import pytest
import torch

from roboverse_learn.il.policies.inversion_osd.source_model import ResidualTrajectorySource


def test_residual_source_is_identity_at_initialization():
    source = ResidualTrajectorySource(condition_dim=7, horizon=4, action_dim=3, hidden_dim=16)
    condition = torch.randn(5, 7)
    noise = torch.randn(5, 4, 3)

    torch.testing.assert_close(source(condition, noise), noise)


def test_residual_source_validates_noise_shape():
    source = ResidualTrajectorySource(condition_dim=7, horizon=4, action_dim=3, hidden_dim=16)

    with pytest.raises(ValueError, match="noise shape"):
        source(torch.randn(5, 7), torch.randn(5, 3, 3))
