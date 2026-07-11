"""Unit tests for TrendEstimator (second-order weighted polyfit extrapolator)."""
import torch

from roboverse_learn.il.policies.nominal_innovation.trend import TrendEstimator


def _make_linear_history(est, a_t, v_true):
    """Noise-free linear trajectory: a_k = a_t + s_k * v."""
    s = est.s  # (n,) time anchors, ending at 0
    return a_t + s.view(1, -1, 1) * v_true.unsqueeze(1)


def test_output_shape():
    est = TrendEstimator(n_obs_steps=8, future_horizon=8)
    x = torch.randn(4, 8, 5)
    out = est(x)
    assert out.shape == (4, 8, 5)


def test_polyfit_linear_exact():
    # Disable percentile clipping so exact recovery is asserted on the signal.
    est = TrendEstimator(n_obs_steps=8, future_horizon=8, v_clip_percentile=100.0, b_clip_percentile=100.0)
    torch.manual_seed(0)
    a_t = torch.randn(4, 1, 3)
    v_true = torch.randn(4, 3)
    hist = _make_linear_history(est, a_t, v_true)
    out = est(hist)
    # rho ~ 1 for noise-free linear data
    assert torch.allclose(est.rho, torch.ones_like(est.rho), atol=1e-3)
    # extrapolation must match a_t + u_h * v
    expected = a_t + est.u.view(1, -1, 1) * v_true.unsqueeze(1)
    assert torch.allclose(out, expected, atol=1e-3)


def test_polyfit_quadratic_exact():
    # lambda_b=0 so the regularizer does not shrink the b coefficient; clip off.
    est = TrendEstimator(n_obs_steps=8, future_horizon=8, lambda_b=0.0,
                         v_clip_percentile=100.0, b_clip_percentile=100.0)
    torch.manual_seed(1)
    a_t = torch.randn(4, 1, 3)
    v_true = torch.randn(4, 3)
    b_true = torch.randn(4, 3) * 0.3
    s = est.s
    hist = a_t + s.view(1, -1, 1) * v_true.unsqueeze(1) + 0.5 * s.view(1, -1, 1) ** 2 * b_true.unsqueeze(1)
    out = est(hist)
    assert torch.allclose(est.rho, torch.ones_like(est.rho), atol=1e-3)
    expected = a_t + est.u.view(1, -1, 1) * v_true.unsqueeze(1) + 0.5 * est.u.view(1, -1, 1) ** 2 * b_true.unsqueeze(1)
    assert torch.allclose(out, expected, atol=1e-3)


def test_rho_gating_high_error():
    # Jittery random history -> large fit error -> rho ~ 0 -> output collapses to a_t.
    est = TrendEstimator(n_obs_steps=8, future_horizon=8)
    torch.manual_seed(2)
    hist = torch.randn(16, 8, 3)  # large variance, no smooth trend
    out = est(hist)
    assert est.rho.mean().item() < 0.05
    a_t = hist[:, -1:, :]
    assert (out - a_t).abs().max().item() < 0.1


def test_detach_no_grad():
    est = TrendEstimator(n_obs_steps=8, future_horizon=8)
    x = torch.randn(2, 8, 3, requires_grad=True)
    out = est(x)
    assert out.requires_grad is False
