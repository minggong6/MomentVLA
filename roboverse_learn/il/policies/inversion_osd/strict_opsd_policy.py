"""Inversion-privileged on-policy self-distillation for action flow policies."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from roboverse_learn.il.policies.dp.models.diffusion.conditional_unet1d import ConditionalUnet1D
from roboverse_learn.il.policies.fm.fm_unet_image_policy import FlowMatchingUnetImagePolicy
from roboverse_learn.il.policies.inversion_osd.flow_solver import midpoint_rollout
from roboverse_learn.il.utils.pytorch_util import dict_apply


def privileged_velocity_target(
    teacher_velocity: torch.Tensor,
    student_state: torch.Tensor,
    reference_state: torch.Tensor,
    correction_gain: float,
) -> torch.Tensor:
    """Add a local reference-trajectory correction to a frozen teacher field."""
    return teacher_velocity + correction_gain * (reference_state - student_state)


class StrictInversionOPSDFlowMatchingUnetImagePolicy(FlowMatchingUnetImagePolicy):
    """Treat inverse-source generation as the first flow in one sampling chain.

    A compact conditional source flow transports Gaussian noise to the inverse
    source distribution.  The regular action flow then transports that source to
    an action trajectory.  During post-training the action flow is supervised at
    states visited by its deployed midpoint sampler, using a frozen base teacher
    plus a local correction toward the corresponding privileged inverse trajectory.
    """

    VALID_STAGES = ("source_only", "opsd_only", "joint")
    VALID_INFERENCE_SOURCES = ("gaussian", "learned")

    def __init__(
        self,
        *args,
        source_num_inference_steps: int = 2,
        source_diffusion_step_embed_dim: int = 128,
        source_down_dims=(64, 128, 256),
        source_kernel_size: int = 3,
        source_n_groups: int = 8,
        source_cond_predict_scale: bool = True,
        posttrain_stage: str = "joint",
        inference_source: str = "learned",
        correction_gain: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not self.obs_as_global_cond:
            raise ValueError("Strict inversion OPSD requires obs_as_global_cond=True")
        if source_num_inference_steps <= 0:
            raise ValueError("source_num_inference_steps must be positive")
        if correction_gain < 0.0:
            raise ValueError("correction_gain must be non-negative")

        condition_dim = self.obs_feature_dim * self.n_obs_steps
        self.source_model = ConditionalUnet1D(
            input_dim=self.action_dim,
            local_cond_dim=None,
            global_cond_dim=condition_dim,
            diffusion_step_embed_dim=source_diffusion_step_embed_dim,
            down_dims=source_down_dims,
            kernel_size=source_kernel_size,
            n_groups=source_n_groups,
            cond_predict_scale=source_cond_predict_scale,
        )
        # Before source training, a zero field preserves the base policy's N(0, I)
        # source exactly instead of injecting a random source-network bias.
        final_layer = self.source_model.final_conv[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

        self.source_num_inference_steps = source_num_inference_steps
        self.posttrain_stage = self._validate_choice("posttrain_stage", posttrain_stage, self.VALID_STAGES)
        self.inference_source = self._validate_choice(
            "inference_source",
            inference_source,
            self.VALID_INFERENCE_SOURCES,
        )
        self.correction_gain = correction_gain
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
        """Load the base action flow while retaining the new zero source flow."""
        own_state = self.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in own_state and own_state[key].shape == value.shape
        }
        incompatible = self.load_state_dict(compatible, strict=False)
        return {
            "missing": tuple(incompatible.missing_keys),
            "unexpected": tuple(sorted(set(state_dict) - set(compatible))),
        }

    def load_source_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> int:
        """Load only a previously cold-started source flow from a full policy state."""
        prefix = "source_model."
        source_state = {key[len(prefix) :]: value for key, value in state_dict.items() if key.startswith(prefix)}
        if not source_state:
            raise ValueError("source initialization checkpoint contains no source_model weights")
        self.source_model.load_state_dict(source_state, strict=True)
        return len(source_state)

    def configure_trainable_parameters(self, *, freeze_encoder: bool = True) -> None:
        train_source = self.posttrain_stage in {"source_only", "joint"}
        train_action = self.posttrain_stage in {"opsd_only", "joint"}
        self.source_model.requires_grad_(train_source)
        self.model.requires_grad_(train_action)
        self.obs_encoder.requires_grad_(train_action and not freeze_encoder)
        if freeze_encoder:
            self.obs_encoder.eval()

    def _encode_normalized_observation(self, normalized_obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        value = next(iter(normalized_obs.values()))
        batch_size = value.shape[0]
        encoder_input = dict_apply(
            normalized_obs,
            lambda x: x[:, : self.n_obs_steps].reshape(-1, *x.shape[2:]),
        )
        return self.obs_encoder(encoder_input).reshape(batch_size, -1)

    def _action_velocity(self, state: torch.Tensor, time: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.model(state, time, local_cond=None, global_cond=condition)

    def _source_velocity(self, state: torch.Tensor, time: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.source_model(state, time, local_cond=None, global_cond=condition)

    def _rollout_source(
        self,
        condition: torch.Tensor,
        *,
        generator=None,
        learned: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn(
            (condition.shape[0], self.horizon, self.action_dim),
            device=condition.device,
            dtype=condition.dtype,
            generator=generator,
        )
        if learned is None:
            learned = self.inference_source == "learned"
        if not learned:
            return noise, noise
        source = midpoint_rollout(
            self._source_velocity,
            noise,
            condition,
            self.source_num_inference_steps,
        )
        return source, noise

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
            raise ValueError("global_cond is required for strict inversion OPSD sampling")
        source, _ = self._rollout_source(global_cond, generator=generator)
        source = source.clone()
        source[condition_mask] = condition_data[condition_mask]
        action = midpoint_rollout(
            self._action_velocity,
            source,
            global_cond,
            self.num_inference_steps,
        )
        action[condition_mask] = condition_data[condition_mask]
        return action

    def _source_opsd_loss(
        self,
        condition: torch.Tensor,
        inverse_source: torch.Tensor,
        *,
        differentiable_sampler: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Distill the source flow on states visited by its own finite-step solver."""
        noise = torch.randn_like(inverse_source)
        rollout_context = torch.enable_grad() if differentiable_sampler else torch.no_grad()
        with rollout_context:
            source, trace = midpoint_rollout(
                self._source_velocity,
                noise,
                condition,
                self.source_num_inference_steps,
                return_trace=True,
            )

        teacher_velocity = inverse_source - noise
        query_losses = []
        for query_state, query_time in zip(
            (*trace.start_states, *trace.midpoint_states),
            (*trace.start_times, *trace.midpoint_times),
        ):
            if not differentiable_sampler:
                query_state = query_state.detach()
            expanded_time = query_time.view(-1, 1, 1)
            reference_state = (1.0 - expanded_time) * noise + expanded_time * inverse_source
            target_velocity = privileged_velocity_target(
                teacher_velocity,
                query_state,
                reference_state,
                self.correction_gain,
            ).detach()
            prediction = self._source_velocity(query_state, query_time, condition)
            query_losses.append(F.mse_loss(prediction, target_velocity))
        return torch.stack(query_losses).mean(), source

    def _opsd_loss(
        self,
        condition: torch.Tensor,
        reference_endpoints: torch.Tensor,
        reference_midpoints: torch.Tensor,
        teacher_model: nn.Module,
        *,
        learned_source: bool,
        behavior_source: Optional[torch.Tensor] = None,
        differentiable_sampler: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rollout_context = torch.enable_grad() if differentiable_sampler else torch.no_grad()
        with rollout_context:
            if behavior_source is None:
                source, _ = self._rollout_source(condition, learned=learned_source)
            else:
                source = behavior_source if differentiable_sampler else behavior_source.detach()
            endpoint, trace = midpoint_rollout(
                self._action_velocity,
                source,
                condition,
                self.num_inference_steps,
                return_trace=True,
            )

        query_losses = []
        correction_squares = []
        teacher_squares = []
        reference_errors = []
        for step, (start_state, start_time, midpoint_state, midpoint_time) in enumerate(
            zip(trace.start_states, trace.start_times, trace.midpoint_states, trace.midpoint_times),
        ):
            queries = (
                (start_state, start_time, reference_endpoints[:, step]),
                (midpoint_state, midpoint_time, reference_midpoints[:, step]),
            )
            for query_state, query_time, reference_state in queries:
                if not differentiable_sampler:
                    query_state = query_state.detach()
                with torch.no_grad():
                    teacher_velocity = teacher_model(
                        query_state,
                        query_time,
                        local_cond=None,
                        global_cond=condition,
                    )
                    target_velocity = privileged_velocity_target(
                        teacher_velocity,
                        query_state.detach(),
                        reference_state,
                        self.correction_gain,
                    )
                    correction = target_velocity - teacher_velocity
                prediction = self._action_velocity(query_state, query_time, condition)
                query_losses.append(F.mse_loss(prediction, target_velocity))
                correction_squares.append(correction.square().mean())
                teacher_squares.append(teacher_velocity.square().mean())
                reference_errors.append((query_state - reference_state).square().mean())

        loss = torch.stack(query_losses).mean()
        diagnostics = {
            "behavior_endpoint": endpoint,
            "correction_rms": torch.stack(correction_squares).mean().sqrt(),
            "teacher_velocity_rms": torch.stack(teacher_squares).mean().sqrt(),
            "reference_query_rmse": torch.stack(reference_errors).mean().sqrt(),
        }
        return loss, diagnostics

    def compute_strict_loss(
        self,
        batch,
        inverse_source: torch.Tensor,
        reference_endpoints: torch.Tensor,
        reference_midpoints: torch.Tensor,
        teacher_model: Optional[nn.Module],
    ) -> torch.Tensor:
        """Train source and action flows with stage-specific gradient boundaries.

        In the ``joint`` stage the source and action samplers form one composed
        computation graph.  The action OPSD loss therefore backpropagates through
        the action rollout and into the learned source flow.  Teacher velocities
        and cached inverse/reference states are always treated as constants.
        """
        normalized_obs = self.normalizer.normalize(batch["obs"])
        target = self.normalizer["action"].normalize(batch["action"])
        condition = self._encode_normalized_observation(normalized_obs)
        inverse_source = inverse_source.to(device=target.device, dtype=target.dtype)
        reference_endpoints = reference_endpoints.to(device=target.device, dtype=target.dtype)
        reference_midpoints = reference_midpoints.to(device=target.device, dtype=target.dtype)

        expected_endpoint_shape = (
            target.shape[0],
            self.num_inference_steps + 1,
            self.horizon,
            self.action_dim,
        )
        expected_midpoint_shape = (
            target.shape[0],
            self.num_inference_steps,
            self.horizon,
            self.action_dim,
        )
        if reference_endpoints.shape != expected_endpoint_shape:
            raise ValueError(
                f"reference endpoints must have shape {expected_endpoint_shape}, "
                f"got {tuple(reference_endpoints.shape)}",
            )
        if reference_midpoints.shape != expected_midpoint_shape:
            raise ValueError(
                f"reference midpoints must have shape {expected_midpoint_shape}, "
                f"got {tuple(reference_midpoints.shape)}",
            )

        losses = []
        source_loss = None
        opsd_loss = None
        behavior_source = None
        diagnostics: Dict[str, torch.Tensor] = {}
        differentiable_sampler = self.posttrain_stage == "joint"
        if self.posttrain_stage in {"source_only", "joint"}:
            source_loss, behavior_source = self._source_opsd_loss(
                condition,
                inverse_source,
                differentiable_sampler=differentiable_sampler,
            )
            losses.append(source_loss)
        if self.posttrain_stage in {"opsd_only", "joint"}:
            if teacher_model is None:
                raise ValueError("teacher_model is required for OPSD stages")
            opsd_loss, diagnostics = self._opsd_loss(
                condition,
                reference_endpoints,
                reference_midpoints,
                teacher_model,
                learned_source=self.posttrain_stage == "joint",
                behavior_source=behavior_source,
                differentiable_sampler=differentiable_sampler,
            )
            losses.append(opsd_loss)
        loss = torch.stack(losses).mean()

        with torch.no_grad():
            if behavior_source is None:
                learned_source, _ = self._rollout_source(condition, learned=True)
            else:
                learned_source = behavior_source
            self.last_metrics = {
                "source_opsd_loss": float(source_loss.detach()) if source_loss is not None else 0.0,
                "opsd_loss": float(opsd_loss.detach()) if opsd_loss is not None else 0.0,
                "source_endpoint_rmse": float((learned_source - inverse_source).square().mean().sqrt()),
                "total_loss": float(loss.detach()),
            }
            if diagnostics:
                self.last_metrics.update(
                    {
                        "behavior_endpoint_rmse": float(
                            (diagnostics["behavior_endpoint"] - target).square().mean().sqrt(),
                        ),
                        "correction_rms": float(diagnostics["correction_rms"]),
                        "teacher_velocity_rms": float(diagnostics["teacher_velocity_rms"]),
                        "reference_query_rmse": float(diagnostics["reference_query_rmse"]),
                    },
                )
        return loss
