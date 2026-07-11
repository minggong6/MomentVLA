"""Unit tests for Momentum Memory Flow source priors (MultiScaleEMA only).

Scope note: this smoke implementation only covers the main method
(MultiScaleEMAPrior). Gaussian / MemoryConditionOnly priors and their tests are
skipped per the task instructions.
"""
import torch

from roboverse_learn.il.policies.momentum_flow.legendre_codec import LegendreActionCodec
from roboverse_learn.il.policies.momentum_flow.priors import (
    MultiScaleEMAPrior,
)


def _hist(B=4, T=8, D=9):
    return torch.randn(B, T, D)


def test_multiscale_prior_shape_and_stats():
    codec = LegendreActionCodec()
    prior = MultiScaleEMAPrior()
    out = prior.compute_source(_hist(), codec, training=False, source_sigma=0.02)
    assert out["C0"].shape == (4, 7, 9)
    assert out["memory_feat"] is None
    assert out["rho"].shape == (4,)
    assert out["v_mom"].shape == (4, 9)


def test_multiscale_inference_deterministic():
    codec = LegendreActionCodec()
    prior = MultiScaleEMAPrior()
    hist = _hist()
    out1 = prior.compute_source(hist, codec, training=False, source_sigma=0.02)
    out2 = prior.compute_source(hist, codec, training=False, source_sigma=0.02)
    assert torch.allclose(out1["C0"], out2["C0"])


def test_multiscale_training_adds_noise():
    codec = LegendreActionCodec()
    prior = MultiScaleEMAPrior()
    hist = _hist()
    out1 = prior.compute_source(hist, codec, training=True, source_sigma=0.02)
    out2 = prior.compute_source(hist, codec, training=True, source_sigma=0.02)
    assert not torch.allclose(out1["C0"], out2["C0"])
