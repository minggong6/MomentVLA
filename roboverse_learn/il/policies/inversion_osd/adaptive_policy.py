"""Adaptive-source Flow Matching trained through its deployed sampler."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

import torch
import torch.nn.functional as F

from roboverse_learn.il.policies.fm.fm_unet_image_policy import FlowMatchingUnetImagePolicy
from roboverse_learn.il.policies.inversion_osd.flow_solver import midpoint_rollout
from roboverse_learn.il.policies.inversion_osd.source_model import ResidualTrajectorySource
from roboverse_learn.il.utils.pytorch_util import dict_apply


class AdaptiveSourceOnSamplerFlowMatchingUnetImagePolicy(FlowMatchingUnetImagePolicy):
    """Jointly learn a residual source and finite-step FM sampler with one loss.

    The post-training objective is endpoint regression through the exact midpoint
    sampler used at inference.  Consequently all intermediate states are sampled
    on-policy; no straight-interpolation states, cached inversion labels, or
    auxiliary source losses are used.
    """

    VALID_STAGES = ("source_only", "on_sampler_only", "joint")
    VALID_INFERENCE_SOURCES = ("gaussian", "learned")

    def __init__(
        self,
        *args,
        source_hidden_dim: int = 512,
        residual_scale: float = 0.5,
        source_temperature: float = 1.0,
        deterministic_source: bool = False,
        inference_source: str = "learned",
        posttrain_stage: str = "joint",
        candidate_count: int = 1,
        softmin_temperature: float = 0.05,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not self.obs_as_global_cond:
            raise ValueError("Adaptive source currently requires obs_as_global_cond=True")
        if source_temperature < 0.0:
            raise ValueError(f"source_temperature must be non-negative, got {source_temperature}")
        if candidate_count <= 0:
            raise ValueError(f"candidate_count must be positive, got {candidate_count}")
        if softmin_temperature <= 0.0:
            raise ValueError(f"softmin_temperature must be positive, got {softmin_temperature}")
        condition_dim = self.obs_feature_dim * self.n_obs_steps
        self.source_model = ResidualTrajectorySource(
            condition_dim=condition_dim,
            horizon=self.horizon,
            action_dim=self.action_dim,
            hidden_dim=source_hidden_dim,
            residual_scale=residual_scale,
        )
        self.source_temperature = source_temperature
        self.deterministic_source = deterministic_source
        self.inference_source = self._validate_choice(
            "inference_source",
            inference_source,
            self.VALID_INFERENCE_SOURCES,
        )
        self.posttrain_stage = self._validate_choice("posttrain_stage", posttrain_stage, self.VALID_STAGES)
        self.candidate_count = candidate_count
        self.softmin_temperature = softmin_temperature
        self.last_metrics: Dict[str, float] = {}

    @staticmethod
    def _validate_choice(name: str, value: str, choices: Iterable[str]) -> str:
        choices_tuple = tuple(choices)
        if value not in choices_tuple:
            raise ValueError(f"{name} must be one of {choices_tuple}, got {value!r}")
        return value

    def set_posttrain_stage(self, stage: str) -> None:
        self.posttrain_stage = self._validate_choice("posttrain_stage", stage, self.VALID_STAGES)

    def set_inference_source(self, source: str) -> None:
        self.inference_source = self._validate_choice(
            "inference_source",
            source,
            self.VALID_INFERENCE_SOURCES,
        )

    def load_base_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Tuple[str, ...]]:
        """Load shape-compatible FM weights while leaving the residual source at identity."""
        own_state = self.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in own_state and own_state[key].shape == value.shape
        }
        incompatible = self.load_state_dict(compatible, strict=False)
        unexpected_base = tuple(sorted(set(state_dict) - set(compatible)))
        return {
            "missing": tuple(incompatible.missing_keys),
            "unexpected": unexpected_base,
        }

    def configure_trainable_parameters(self, *, freeze_encoder: bool = True) -> None:
        train_flow = self.posttrain_stage in {"on_sampler_only", "joint"}
        train_source = self.posttrain_stage in {"source_only", "joint"}
        self.model.requires_grad_(train_flow)
        self.source_model.requires_grad_(train_source)
        self.obs_encoder.requires_grad_(train_flow and not freeze_encoder)
        if freeze_encoder:
            self.obs_encoder.eval()

    def _encode_normalized_observation(self, normalized_obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        value = next(iter(normalized_obs.values()))
        batch_size = value.shape[0]
        encoder_input = dict_apply(
            normalized_obs,
            lambda x: x[:, : self.n_obs_steps].reshape(-1, *x.shape[2:]),
        )
        features = self.obs_encoder(encoder_input)
        return features.reshape(batch_size, -1)

    def _velocity(self, state: torch.Tensor, time: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.model(state, time, local_cond=None, global_cond=condition)

    def _sample_noise(
        self,
        shape,
        *,
        device: torch.device,
        dtype: torch.dtype,
        generator=None,
    ) -> torch.Tensor:
        if self.deterministic_source or self.source_temperature == 0.0:
            return torch.zeros(shape, device=device, dtype=dtype)
        return self.source_temperature * torch.randn(
            shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )

    def _sample_source(self, condition: torch.Tensor, *, generator=None) -> Tuple[torch.Tensor, torch.Tensor]:
        noise = self._sample_noise(
            (condition.shape[0], self.horizon, self.action_dim),
            device=condition.device,
            dtype=condition.dtype,
            generator=generator,
        )
        if self.inference_source == "gaussian":
            return noise, noise
        return self.source_model(condition, noise), noise

    def conditional_sample(
        self,
        condition_data,
        condition_mask,
        local_cond=None,
        global_cond=None,
        generator=None,
        **kwargs,
    ):
        del local_cond, kwargs
        if global_cond is None:
            raise ValueError("global_cond is required for adaptive-source sampling")
        source, _ = self._sample_source(global_cond, generator=generator)
        source = source.clone()
        source[condition_mask] = condition_data[condition_mask]
        trajectory = midpoint_rollout(
            self._velocity,
            source,
            global_cond,
            self.num_inference_steps,
        )
        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    def compute_loss(self, batch):
        """Regress expert endpoints through states visited by the deployed solver."""
        normalized_obs = self.normalizer.normalize(batch["obs"])
        target = self.normalizer["action"].normalize(batch["action"])
        condition = self._encode_normalized_observation(normalized_obs)
        batch_size = target.shape[0]
        candidates = self.candidate_count

        repeated_condition = condition.repeat_interleave(candidates, dim=0)
        repeated_target = target.repeat_interleave(candidates, dim=0)
        source, noise = self._sample_source(repeated_condition)
        endpoint = midpoint_rollout(
            self._velocity,
            source,
            repeated_condition,
            self.num_inference_steps,
        )

        per_candidate_loss = F.smooth_l1_loss(endpoint, repeated_target, reduction="none").mean(dim=(1, 2))
        per_candidate_loss = per_candidate_loss.reshape(batch_size, candidates)
        if candidates == 1:
            loss = per_candidate_loss.mean()
        else:
            temperature = self.softmin_temperature
            loss = -temperature * (
                torch.logsumexp(-per_candidate_loss / temperature, dim=1) - math.log(candidates)
            ).mean()

        with torch.no_grad():
            squared_error = (endpoint - repeated_target).square().mean(dim=(1, 2)).reshape(batch_size, candidates)
            source_shift = source - noise
            self.last_metrics = {
                "endpoint_rmse": float(squared_error.mean().sqrt()),
                "best_of_k_endpoint_rmse": float(squared_error.min(dim=1).values.mean().sqrt()),
                "source_shift_rms": float(source_shift.square().mean().sqrt()),
                "source_rms": float(source.square().mean().sqrt()),
                "total_loss": float(loss),
            }
        return loss
