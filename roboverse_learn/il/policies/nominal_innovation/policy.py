"""
Nominal-to-Innovation Flow Matching Policy (Smoke)

Variant of A2A where the flow source z0 is the action-encoder of a nominal future
trajectory (A_bar_plus) produced by second-order extrapolation of the history
states, instead of the encoded history itself. The trend estimator is
parameter-free and detached (smoke option A).

Only the flow source changes. Target z1, condition c, flow_net, action_decoder
and flow_matcher are reused from A2A unchanged.
"""
from typing import Dict

import torch
import torch.nn.functional as F

from roboverse_learn.il.policies.a2a.a2a_policy import A2AImagePolicy
from roboverse_learn.il.policies.nominal_innovation.trend import TrendEstimator
from roboverse_learn.il.utils.pytorch_util import dict_apply


class NominalInnovationPolicy(A2AImagePolicy):
    """A2A policy whose flow source is a nominal extrapolated future (A_bar_plus).

    Source z0 = action_encoder(A_bar_plus + sigma*eps)   (training)
                action_encoder(A_bar_plus)               (inference)
    where A_bar_plus = TrendEstimator(history).detach().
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
        trend_estimator: dict,
        source_sigma: float = 0.02,
        decode_flow_latents=True,
        consistency_weight=1.0,
        enc_contrastive_weight=0.0,
        flow_contrastive_weight=0.0,
        latent_dim=512,
        action_ae=None,
        **kwargs,
    ):
        # Consume trend_estimator config before super (A2A __init__ has **kwargs).
        te_cfg = dict(trend_estimator)
        super().__init__(
            shape_meta=shape_meta,
            obs_encoder=obs_encoder,
            horizon=horizon,
            n_action_steps=n_action_steps,
            n_obs_steps=n_obs_steps,
            flow_net=flow_net,
            flow_matcher=flow_matcher,
            decode_flow_latents=decode_flow_latents,
            consistency_weight=consistency_weight,
            enc_contrastive_weight=enc_contrastive_weight,
            flow_contrastive_weight=flow_contrastive_weight,
            latent_dim=latent_dim,
            action_ae=action_ae,
            **kwargs,
        )
        self.source_sigma = source_sigma
        # A_bar_plus horizon must match action_encoder.pred_horizon (= n_action_steps).
        self.trend_estimator = TrendEstimator(
            n_obs_steps=n_obs_steps,
            future_horizon=n_action_steps,
            eta=te_cfg["eta"],
            gamma=te_cfg["gamma"],
            lambda_b=te_cfg["lambda_b"],
            v_clip_percentile=te_cfg["v_clip"],
            b_clip_percentile=te_cfg["b_clip"],
        )
        # Populated by compute_loss; read by the runner for logging (backward-compatible).
        self.last_metrics: dict = {}

    def _compute_source(self, nobs):
        """Encode the nominal future A_bar_plus into the flow source z0.

        Returns:
            z0: (B, latent_dim) flow source latent.
            nominal_future: (B, future_horizon, D) detached A_bar_plus (pre-noise).
        """
        history_states = nobs["agent_pos"][:, : self.n_obs_steps, :]  # (B, n_obs, D)
        nominal_future = self.trend_estimator(history_states)  # (B, H, D) detached
        if self.training and self.source_sigma > 0:
            nominal_future = nominal_future + self.source_sigma * torch.randn_like(nominal_future)
        z0 = self.action_encoder(nominal_future)  # (B, latent_dim)
        return z0, nominal_future

    def compute_loss(self, batch):
        assert "valid_mask" not in batch
        nobs = self.normalizer.normalize(batch["obs"])
        nactions = self.normalizer["action"].normalize(batch["action"])
        batch_size = nactions.shape[0]

        # Condition: visual obs latents (same as A2A, a2a_policy.py:150-153)
        this_nobs = dict_apply(nobs, lambda x: x[:, : self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        nobs_features = nobs_features.reshape(batch_size, -1)
        obs_latents = self.obs_projector(nobs_features)

        # Source: nominal future A_bar_plus (CHANGED from history_action_encoder)
        z0, nominal_future = self._compute_source(nobs)

        # Target: real future actions (same as A2A, a2a_policy.py:159-163)
        future_start = self.n_obs_steps - 1  # = 7 (current time index)
        future_end = future_start + self.n_action_steps  # = 15
        future_actions = nactions[:, future_start:future_end, :]  # (B, H, D)
        future_action_latents = self.action_encoder(future_actions)  # z1

        # Flow matching: z0 -> z1, conditioned on obs_latents
        flow_loss, metrics = self.flow_matcher.compute_loss(
            self.flow_net,
            target=future_action_latents,
            start=z0,
            global_cond=obs_latents,
        )
        loss = flow_loss
        metrics["flow_loss"] = flow_loss.item()

        # Encoder contrastive loss (same as A2A)
        if self.enc_contrastive_weight > 0:
            image_features = obs_latents.view(batch_size, -1)
            action_features = future_action_latents.view(batch_size, -1)
            contrastive_loss = self._compute_contrastive_loss(image_features, action_features)
            loss += self.enc_contrastive_weight * contrastive_loss
            metrics["enc_contrastive_loss"] = contrastive_loss.item()

        # Flow latent decoding (same as A2A, but start=z0)
        if self.decode_flow_latents:
            action_latents_pred = self.flow_matcher.sample(
                self.flow_net,
                shape=(batch_size, self.latent_dim),
                device=obs_latents.device,
                start=z0,
                num_steps=self.num_sampling_steps,
                global_cond=obs_latents,
            )
            if self.consistency_weight > 0:
                consistency_loss = F.mse_loss(action_latents_pred, future_action_latents)
                loss += self.consistency_weight * consistency_loss
                metrics["consistency_loss"] = consistency_loss.item()

            if self.flow_contrastive_weight > 0:
                image_features = obs_latents.view(batch_size, -1)
                action_features = action_latents_pred.view(batch_size, -1)
                contrastive_loss = self._compute_contrastive_loss(image_features, action_features)
                loss += self.flow_contrastive_weight * contrastive_loss
                metrics["flow_contrastive_loss"] = contrastive_loss.item()

            if self.action_ae["flow_recon_weight"] > 0:
                actions_recon = self.action_decoder(action_latents_pred)
                action_recon_loss = F.l1_loss(actions_recon, future_actions)
                metrics["flow_action_recon_loss"] = action_recon_loss.item()
                loss += self.action_ae["flow_recon_weight"] * action_recon_loss
        else:
            action_latents_pred = future_action_latents

        # Encoder reconstruction losses (same as A2A, a2a_policy.py:217-221)
        if self.action_ae["enc_recon_weight"] > 0:
            actions_recon = self.action_decoder(future_action_latents)
            action_recon_loss = F.l1_loss(actions_recon, future_actions)
            metrics["enc_action_recon_loss"] = action_recon_loss.item()
            loss += self.action_ae["enc_recon_weight"] * action_recon_loss

        # --- NEW: log-only metrics (do not contribute to loss) ---
        with torch.no_grad():
            nominal_gap = torch.mean(torch.abs(future_actions - nominal_future)).item()
            innovation_energy = torch.mean(torch.abs(future_action_latents - z0)).item()
            rho = self.trend_estimator.rho
            err = self.trend_estimator.error
            rho_mean = rho.mean().item() if rho is not None else 0.0
            error_mean = err.mean().item() if err is not None else 0.0
        self.last_metrics = {
            "nominal_gap": nominal_gap,
            "innovation_energy": innovation_energy,
            "rho_mean": rho_mean,
            "trend_error_mean": error_mean,
        }

        return loss

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B = value.shape[0]

        # Condition (same as A2A)
        this_nobs = dict_apply(nobs, lambda x: x[:, : self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        nobs_features = nobs_features.reshape(B, -1)
        obs_latents = self.obs_projector(nobs_features)

        # Source: nominal future A_bar_plus (CHANGED); no noise at inference
        z0, _ = self._compute_source(nobs)

        action_latents_pred = self.flow_matcher.sample(
            self.flow_net,
            shape=(B, self.latent_dim),
            device=obs_latents.device,
            num_steps=self.num_sampling_steps,
            start=z0,
            global_cond=obs_latents,
            return_traces=False,
        )

        with torch.no_grad():
            action_pred = self.action_decoder(action_latents_pred)

        action_pred = self.normalizer["action"].unnormalize(action_pred)
        action = action_pred[:, : self.n_action_steps]  # (B, n_action_steps, D)
        return {"action": action, "action_pred": action_pred}
