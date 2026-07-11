"""Unit tests for MomentumMemory (multi-scale EMA velocity + credibility gate)."""
import torch

from roboverse_learn.il.policies.momentum_flow.momentum_memory import MomentumMemory


def test_output_shape():
    mem = MomentumMemory()
    hist = torch.randn(4, 8, 9)
    out = mem(hist)
    assert out["v_mom"].shape == (4, 9)
    assert out["a_t"].shape == (4, 9)
    assert out["rho"].shape == (4,)
    assert out["e_t"].shape == (4,)
    assert out["u_fast"].shape == (4, 9)
    assert out["u_mid"].shape == (4, 9)
    assert out["u_slow"].shape == (4, 9)


def _linear_history(v_true, B=4, T=8, D=9):
    """Constant-velocity history: a_k = a_t + s_k * v, s_k = -(T-1-k), a_t = 0."""
    a_t = torch.zeros(B, D)
    k = torch.arange(T).float()
    s = -(T - 1 - k)  # (T,), s[-1] = 0 (current frame)
    return a_t.unsqueeze(1) + s.view(1, T, 1) * v_true.unsqueeze(1)  # (B, T, D)


def test_constant_velocity_recovers_direction_and_high_rho():
    # Small smooth motion -> EMA recovers most of v_true, replay error tiny, rho ~ 1.
    mem = MomentumMemory()
    v_true = torch.randn(4, 9) * 0.05  # small magnitude
    hist = _linear_history(v_true)
    out = mem(hist)
    v_mom = out["v_mom"]
    # Scalar projection factor of v_mom onto v_true (EMA converges to ~0.88 after 7 steps).
    factor = (v_mom * v_true).sum(dim=1) / (v_true * v_true).sum(dim=1)
    assert (factor > 0.7).all() and (factor < 1.05).all(), factor
    assert out["rho"].mean().item() > 0.9, out["rho"].mean().item()


def test_rho_gating_jittery_history():
    # Jittery random history -> large replay error -> rho pinned to floor 0.1.
    mem = MomentumMemory()
    torch.manual_seed(0)
    hist = torch.randn(16, 8, 9)  # unit-variance noise, no smooth trend
    out = mem(hist)
    assert out["rho"].mean().item() < 0.2, out["rho"].mean().item()
    assert (out["rho"] >= 0.1 - 1e-6).all()  # floor enforced


def test_detach_no_grad():
    mem = MomentumMemory()
    hist = torch.randn(2, 8, 9, requires_grad=True)
    out = mem(hist)
    assert out["v_mom"].requires_grad is False
    assert out["rho"].requires_grad is False


def test_no_learnable_params():
    mem = MomentumMemory()
    assert list(mem.parameters()) == []
