"""Unit tests for LegendreActionCodec (parameter-free Legendre basis projection)."""
import torch

from roboverse_learn.il.policies.momentum_flow.legendre_codec import LegendreActionCodec


def test_encode_decode_shape():
    codec = LegendreActionCodec(horizon=8, K=6, lam=1e-4)
    A = torch.randn(4, 8, 9)
    C = codec.encode(A)
    assert C.shape == (4, 7, 9)
    A2 = codec.decode(C)
    assert A2.shape == (4, 8, 9)


def test_flatten_unflatten_shape():
    codec = LegendreActionCodec(horizon=8, K=6, lam=1e-4)
    C = torch.randn(4, 7, 9)
    x = codec.flatten(C)
    assert x.shape == (4, 63)
    C2 = codec.unflatten(x)
    assert C2.shape == (4, 7, 9)
    assert torch.allclose(C, C2)


def test_roundtrip_in_span():
    # A generated from random coefficients is exactly in the Legendre span,
    # so encode(decode(C)) must recover C to high precision.
    codec = LegendreActionCodec(horizon=8, K=6, lam=1e-4)
    C = torch.randn(4, 7, 9)
    A = codec.decode(C)
    C2 = codec.encode(A)
    assert torch.allclose(C, C2, atol=1e-3), (C - C2).abs().max()
    A2 = codec.decode(C2)
    assert torch.allclose(A, A2, atol=1e-3)


def test_roundtrip_smooth_signal():
    # A linear-in-h signal (degree 1) is well within the K=6 basis; projection preserves it.
    codec = LegendreActionCodec(horizon=8, K=6, lam=1e-4)
    h = torch.arange(8).float()
    a0 = torch.randn(4, 9)
    v = torch.randn(4, 9) * 0.1
    A = a0.unsqueeze(1) + h.view(1, 8, 1) * v.unsqueeze(1)
    A2 = codec.decode(codec.encode(A))
    assert torch.allclose(A, A2, atol=1e-2), (A - A2).abs().max()


def test_no_learnable_params():
    codec = LegendreActionCodec()
    assert list(codec.parameters()) == []
    assert len(list(codec.buffers())) == 2  # S, P
