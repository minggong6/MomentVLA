"""Inversion-privileged on-sampler distillation experiments and policies."""

from roboverse_learn.il.policies.inversion_osd.source_model import ConditionalGaussianTrajectorySource

__all__ = ["ConditionalGaussianTrajectorySource"]

from .flow_solver import euler_rollout, invert_euler

__all__ = ["euler_rollout", "invert_euler"]
