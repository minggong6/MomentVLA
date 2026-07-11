"""Momentum Memory Flow Matching Policy (v1).

Flow matching in Legendre coefficient space. The flow source C0 is produced by a
pluggable prior (Gaussian / MultiScaleEMA / MemoryConditionOnly). Visual obs are
encoded into the condition c. The flow head is a SimpleFlowNet over the flattened
(K+1)*D = 63-dim coefficient space.

MomentumFlowPolicy does NOT inherit A2AImagePolicy (no action_encoder/decoder/latent
AE); it reuses only the obs_encoder + obs_projector + normalizer + flow_matcher
construction patterns from A2A.

Scope (smoke implementation): only the MultiScaleEMA prior is wired into the
dispatch. Gaussian / MemoryConditionOnly branches raise ValueError.

Spec: docs/design/momentum_memory_flow_v1_spec.md section 3.4.
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from roboverse_learn.il.policies.base_image_policy import BaseImagePolicy
from roboverse_learn.il.policies.momentum_flow.legendre_codec import LegendreActionCodec
from roboverse_learn.il.policies.momentum_flow.priors import (
    MultiScaleEMAPrior,
)
from roboverse_learn.il.utils.models.flow_net import SimpleFlowNet
from roboverse_learn.il.utils.normalizer import LinearNormalizer
from roboverse_learn.il.utils.pytorch_util import dict_apply


class MomentumFlowPolicy(BaseImagePolicy):
    """Flow matching in Legendre coefficient space with a pluggable source prior.

    Flow source  C0 = prior.compute_source(action_hist, codec, training, sigma)
    Flow target  C1 = codec.encode(A_future)
    Condition    c  = obs_encoder + obs_projector  (+ memory_feat for MemoryConditionOnly)
    Flow head    SimpleFlowNet(input_dim=(K+1)*D, condition_dim=c_dim)
    Loss         L_FM + lambda_cons * L_cons + lambda_action * L_action
    """

    def __init__(
        self,
        shape_meta: dict,
        obs_encoder,
        horizon,
        n_action_steps,
        n_obs_steps,
        flow_net,
        flow_matcher,
        legendre,
        prior,
        source_sigma: float = 0.02,
        lambda_cons: float = 1.0,
        lambda_action: float = 0.1,
        latent_dim: int = 512,
        **kwargs,
    ):
        super().__init__()

        action_shape = shape_meta["action"]["shape"]
        assert len(action_shape) == 1
        action_dim = action_shape[0]

        self.horizon = horizon
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.source_sigma = source_sigma
        self.lambda_cons = lambda_cons
        self.lambda_action = lambda_action

        # Visual observation encoder + projector -> condition c (latent_dim).
        self.obs_encoder = obs_encoder
        obs_feature_dim = obs_encoder.output_shape()[0]
        self.obs_projector = nn.Linear(obs_feature_dim * n_obs_steps, latent_dim)

        # Legendre codec (parameter-free).
        lc = OmegaConf.to_container(legendre, resolve=True)
        self.codec = LegendreActionCodec(
            horizon=int(lc["horizon"]), K=int(lc["K"]), lam=float(lc["lam"])
        )

        # Prior (selected by `type`; parameter-free except MemoryConditionOnly's proj).
        prior_cfg = OmegaConf.to_container(prior, resolve=True)
        ptype = prior_cfg.pop("type")
        mem_feat_dim = int(prior_cfg.pop("mem_feat_dim", 64))
        if ptype == "multiscale_ema":
            self.prior = MultiScaleEMAPrior(**prior_cfg)
            condition_dim = latent_dim
        else:
            raise ValueError(f"unknown prior type: {ptype}")
        self.prior_type = ptype
        self.condition_dim = condition_dim

        # Flow head in flattened coefficient space: (K+1)*D = 7*9 = 63.
        coef_dim = (self.codec.K + 1) * action_dim
        fn = flow_net
        self.flow_net = SimpleFlowNet(
            input_dim=coef_dim,
            hidden_dim=fn.hidden_dim,
            output_dim=coef_dim,
            num_layers=fn.num_layers,
            mlp_ratio=fn.mlp_ratio,
            dropout=fn.dropout,
            condition_dim=condition_dim,
        )

        self.flow_matcher = flow_matcher
        self.num_sampling_steps = flow_matcher.num_sampling_steps
        self.normalizer = LinearNormalizer()
        # Populated by compute_loss; read by the runner's last_metrics guard
        # (default_runner.py:283-286, already in place).
        self.last_metrics: dict = {}

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def _compute_condition(self, nobs, batch_size):
        this_nobs = dict_apply(nobs, lambda x: x[:, : self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        nobs_features = nobs_features.reshape(batch_size, -1)
        return self.obs_projector(nobs_features)  # (B, latent_dim)

    def _compute_source_and_cond(self, nobs, obs_latents):
        action_hist = nobs["agent_pos"][:, : self.n_obs_steps, :]  # (B, n_obs, D)
        out = self.prior.compute_source(
            action_hist, self.codec, self.training, self.source_sigma
        )
        C0 = out["C0"]  # (B, K+1, D)
        memory_feat = out.get("memory_feat")
        if memory_feat is None:
            cond = obs_latents
        else:
            cond = torch.cat([obs_latents, memory_feat], dim=-1)
        return C0, cond, out

    def compute_loss(self, batch):
        assert "valid_mask" not in batch
        nobs = self.normalizer.normalize(batch["obs"])
        nactions = self.normalizer["action"].normalize(batch["action"])
        batch_size = nactions.shape[0]

        # Condition + source.
        obs_latents = self._compute_condition(nobs, batch_size)  # (B, latent_dim)
        C0, cond, prior_out = self._compute_source_and_cond(nobs, obs_latents)

        # Target: real future actions encoded in coefficient space.
        future_start = self.n_obs_steps - 1  # 7 (current time index)
        future_end = future_start + self.n_action_steps  # 15
        A_future = nactions[:, future_start:future_end, :]  # (B, 8, D)
        C1 = self.codec.encode(A_future)  # (B, K+1, D)

        # L_FM: flow matching C0 -> C1 in flattened coefficient space.
        C0_flat = self.codec.flatten(C0)  # (B, 63)
        C1_flat = self.codec.flatten(C1)  # (B, 63)
        flow_loss, _ = self.flow_matcher.compute_loss(
            self.flow_net, target=C1_flat, start=C0_flat, global_cond=cond
        )
        loss = flow_loss

        # L_cons: one-step prediction from C0 at t=0 should match C1.
        t0 = torch.zeros(batch_size, device=cond.device, dtype=cond.dtype)
        C1_pred = C0 + self.codec.unflatten(self.flow_net(C0_flat, t0, cond))  # (B, K+1, D)
        cons_loss = F.mse_loss(C1_pred, C1)
        loss = loss + self.lambda_cons * cons_loss

        # L_action: decode predicted coefficients and compare to raw future actions (Huber).
        A_pred = self.codec.decode(C1_pred)  # (B, 8, D)
        action_loss = F.smooth_l1_loss(A_pred, A_future)
        loss = loss + self.lambda_action * action_loss

        # Log-only metrics (do not contribute to loss).
        with torch.no_grad():
            A0 = self.codec.decode(C0)  # (B, 8, D)
            source_gap = torch.mean(torch.abs(A0 - A_future)).item()
            correction_energy = torch.mean(torch.abs(C1 - C0)).item()
            rho = prior_out.get("rho")
            v_mom = prior_out.get("v_mom")
            rho_mean = rho.mean().item() if rho is not None else 0.0
            v_mom_norm = v_mom.norm(dim=-1).mean().item() if v_mom is not None else 0.0
        self.last_metrics = {
            "flow_loss": flow_loss.item(),
            "cons_loss": cons_loss.item(),
            "action_loss": action_loss.item(),
            "source_gap": source_gap,
            "correction_energy": correction_energy,
            "rho_mean": rho_mean,
            "v_mom_norm": v_mom_norm,
        }

        return loss

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B = value.shape[0]

        obs_latents = self._compute_condition(nobs, B)
        # Inference: prior handles its own noise (MultiScaleEMA adds none; Gaussian uses sigma*eps).
        C0, cond, _ = self._compute_source_and_cond(nobs, obs_latents)

        C0_flat = self.codec.flatten(C0)  # (B, 63)
        t0 = torch.zeros(B, device=cond.device, dtype=cond.dtype)
        # Single flow step at t=0 (straight-line ConditionalFlowMatcher -> 1 step is exact).
        C1_hat = C0 + self.codec.unflatten(self.flow_net(C0_flat, t0, cond))  # (B, K+1, D)
        A_hat = self.codec.decode(C1_hat)  # (B, 8, D)

        A_hat = self.normalizer["action"].unnormalize(A_hat)
        action = A_hat[:, : self.n_action_steps]  # (B, 8, D)
        return {"action": action, "action_pred": A_hat}
