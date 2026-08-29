"""Flow Matching policy with an inversion-supervised conditional source."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
import torch.nn.functional as F

from roboverse_learn.il.policies.fm.fm_unet_image_policy import FlowMatchingUnetImagePolicy
from roboverse_learn.il.policies.inversion_osd.flow_solver import MidpointTrace, midpoint_rollout
from roboverse_learn.il.policies.inversion_osd.source_model import ConditionalGaussianTrajectorySource
from roboverse_learn.il.utils.pytorch_util import dict_apply


class InversionOSDFlowMatchingUnetImagePolicy(FlowMatchingUnetImagePolicy):
    """Post-train an FM policy on cached inverse sources and sampler states.

    This class intentionally supports ``obs_as_global_cond=True`` only. The
    accompanying post-training entry point first inverts the demonstration action
    chunks with a frozen base checkpoint and then supplies those inverse sources in
    ``batch["inverse_source"]``. In the joint stage the source is sampled from
    the fitted conditional distribution, while OSD targets come from a frozen
    copy of the base velocity field evaluated on student states.
    """

    VALID_STAGES = ("source_only", "joint")
    VALID_INFERENCE_SOURCES = ("gaussian", "learned")
    VALID_QUERY_POINTS = ("midpoint", "both")
    VALID_OSD_TARGETS = ("teacher", "privileged_endpoint")

    def __init__(
        self,
        *args,
        source_hidden_dim: int = 512,
        source_min_log_std: float = -4.0,
        source_max_log_std: float = 1.5,
        posttrain_stage: str = "joint",
        inference_source: str = "learned",
        source_temperature: float = 1.0,
        deterministic_source: bool = False,
        osd_query_points: str = "midpoint",
        osd_weight: float = 1.0,
        endpoint_weight: float = 0.75,
        preserve_fm_weight: float = 0.15,
        source_nll_weight: float = 0.10,
        source_kl_weight: float = 0.002,
        osd_target: str = "teacher",
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not self.obs_as_global_cond:
            raise ValueError("Inversion OSD currently requires obs_as_global_cond=True")
        condition_dim = self.obs_feature_dim * self.n_obs_steps
        self.source_model = ConditionalGaussianTrajectorySource(
            condition_dim=condition_dim,
            horizon=self.horizon,
            action_dim=self.action_dim,
            hidden_dim=source_hidden_dim,
            min_log_std=source_min_log_std,
            max_log_std=source_max_log_std,
        )
        self.posttrain_stage = self._validate_choice("posttrain_stage", posttrain_stage, self.VALID_STAGES)
        self.inference_source = self._validate_choice(
            "inference_source",
            inference_source,
            self.VALID_INFERENCE_SOURCES,
        )
        self.osd_query_points = self._validate_choice(
            "osd_query_points",
            osd_query_points,
            self.VALID_QUERY_POINTS,
        )
        if source_temperature < 0.0:
            raise ValueError(f"source_temperature must be non-negative, got {source_temperature}")
        self.source_temperature = source_temperature
        self.deterministic_source = deterministic_source
        self.osd_weight = osd_weight
        self.endpoint_weight = endpoint_weight
        self.preserve_fm_weight = preserve_fm_weight
        self.source_nll_weight = source_nll_weight
        self.source_kl_weight = source_kl_weight
        self.osd_target = self._validate_choice("osd_target", osd_target, self.VALID_OSD_TARGETS)
        # The teacher is injected during post-training and deliberately kept out
        # of the module registry/checkpoint. It is only needed for OSD targets.
        self._teacher_model = None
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

    def set_teacher_model(self, teacher_model: torch.nn.Module) -> None:
        """Attach a frozen velocity-field teacher used only during training."""
        teacher_model.eval()
        teacher_model.requires_grad_(False)
        object.__setattr__(self, "_teacher_model", teacher_model)

    def clear_teacher_model(self) -> None:
        """Release the optional teacher before serializing or evaluating."""
        object.__setattr__(self, "_teacher_model", None)

    def load_base_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Tuple[str, ...]]:
        """Load all shape-compatible FM weights while leaving the source at N(0, I)."""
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
        """Freeze modules according to the selected ablation stage."""
        joint = self.posttrain_stage == "joint"
        self.model.requires_grad_(joint)
        self.obs_encoder.requires_grad_(joint and not freeze_encoder)
        self.source_model.requires_grad_(True)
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

    def encode_condition(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode raw policy observations into the FM global condition."""
        normalized_obs = self.normalizer.normalize(obs_dict)
        return self._encode_normalized_observation(normalized_obs)

    def _velocity(self, state: torch.Tensor, time: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.model(state, time, local_cond=None, global_cond=condition)

    def _standard_flow_matching_loss(
        self,
        target: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        source = torch.randn_like(target)
        time = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        time_expanded = time.view(-1, 1, 1)
        state = (1.0 - time_expanded) * source + time_expanded * target
        target_velocity = target - source
        prediction = self._velocity(state, time, condition)
        return F.mse_loss(prediction, target_velocity)

    def _sample_learned_source(
        self,
        condition: torch.Tensor,
        generator=None,
    ) -> torch.Tensor:
        return self.source_model.sample(
            condition,
            generator=generator,
            temperature=self.source_temperature,
            deterministic=self.deterministic_source,
        )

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
            raise ValueError("global_cond is required for inversion OSD sampling")
        if self.inference_source == "learned":
            source = self._sample_learned_source(global_cond, generator=generator)
        else:
            source = torch.randn(
                condition_data.shape,
                device=condition_data.device,
                dtype=condition_data.dtype,
                generator=generator,
            )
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

    def _osd_queries(self, trace: MidpointTrace):
        if self.osd_query_points == "midpoint":
            return zip(trace.midpoint_states, trace.midpoint_times)
        states = []
        times = []
        for start_state, start_time, midpoint_state, midpoint_time in zip(
            trace.start_states,
            trace.start_times,
            trace.midpoint_states,
            trace.midpoint_times,
        ):
            states.extend((start_state, midpoint_state))
            times.extend((start_time, midpoint_time))
        return zip(states, times)

    def compute_loss(self, batch):
        if "inverse_source" not in batch:
            raise KeyError(
                "Inversion OSD post-training requires batch['inverse_source']; "
                "use inversion_osd.posttrain to build and attach the cache.",
            )
        normalized_obs = self.normalizer.normalize(batch["obs"])
        target = self.normalizer["action"].normalize(batch["action"])
        condition = self._encode_normalized_observation(normalized_obs)
        inverse_source = batch["inverse_source"].to(device=target.device, dtype=target.dtype)
        if inverse_source.shape != target.shape:
            raise ValueError(
                f"inverse source shape {tuple(inverse_source.shape)} does not match target {tuple(target.shape)}",
            )

        source_nll = self.source_model.nll(condition, inverse_source)
        source_kl = self.source_model.kl_to_standard_normal(condition)
        if self.posttrain_stage == "source_only":
            loss = source_nll + self.source_kl_weight * source_kl
            self.last_metrics = {
                "source_nll": float(source_nll.detach()),
                "source_kl": float(source_kl.detach()),
                "total_loss": float(loss.detach()),
            }
            return loss

        sampled_source = self._sample_learned_source(condition)
        endpoint, trace = midpoint_rollout(
            self._velocity,
            sampled_source,
            condition,
            self.num_inference_steps,
            return_trace=True,
        )
        endpoint_loss = F.mse_loss(endpoint, target)

        osd_losses = []
        for query_state, query_time in self._osd_queries(trace):
            detached_state = query_state.detach()
            prediction = self._velocity(detached_state, query_time, condition)
            if self.osd_target == "teacher":
                if self._teacher_model is None:
                    raise RuntimeError(
                        "osd_target='teacher' requires set_teacher_model() during post-training",
                    )
                with torch.no_grad():
                    teacher_prediction = self._teacher_model(
                        detached_state,
                        query_time,
                        local_cond=None,
                        global_cond=condition,
                    )
                osd_losses.append(F.mse_loss(prediction, teacher_prediction))
            else:
                remaining_time = (1.0 - query_time).view(-1, 1, 1).clamp_min(1.0e-4)
                privileged_velocity = (target - detached_state) / remaining_time
                osd_losses.append(F.mse_loss(prediction, privileged_velocity.detach()))
        osd_loss = torch.stack(osd_losses).mean()
        preserve_loss = self._standard_flow_matching_loss(target, condition)
        loss = (
            self.osd_weight * osd_loss
            + self.endpoint_weight * endpoint_loss
            + self.preserve_fm_weight * preserve_loss
            + self.source_nll_weight * source_nll
            + self.source_kl_weight * source_kl
        )
        self.last_metrics = {
            "osd_loss": float(osd_loss.detach()),
            "endpoint_loss": float(endpoint_loss.detach()),
            "preserve_fm_loss": float(preserve_loss.detach()),
            "source_nll": float(source_nll.detach()),
            "source_kl": float(source_kl.detach()),
            "source_rms": float(sampled_source.detach().square().mean().sqrt()),
            "total_loss": float(loss.detach()),
        }
        return loss
