"""Offline flow-reversal diagnostics for raw action-space Flow Matching policies."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import dill
import hydra
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from roboverse_learn.il.utils.pytorch_util import dict_apply


class MeanMetrics:
    """Accumulate batch means with sample-count weighting."""

    def __init__(self) -> None:
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, key: str, value: float, count: int) -> None:
        self.sums[key] += value * count
        self.counts[key] += count

    def result(self) -> dict[str, float]:
        return {key: self.sums[key] / self.counts[key] for key in sorted(self.sums)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[2, 4, 6, 10, 20, 50])
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def midpoint_integrate(model, start, global_cond, num_steps: int, reverse: bool = False):
    """Integrate a conditional velocity field with the explicit midpoint method."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")

    x = start
    batch_size = start.shape[0]
    times = torch.linspace(
        1.0 if reverse else 0.0,
        0.0 if reverse else 1.0,
        num_steps + 1,
        device=start.device,
        dtype=start.dtype,
    )
    for index in range(num_steps):
        t_start = times[index].expand(batch_size)
        t_end = times[index + 1].expand(batch_size)
        dt = (t_end - t_start).view(-1, 1, 1)
        velocity_start = model(x, t_start, local_cond=None, global_cond=global_cond)
        x_mid = x + 0.5 * dt * velocity_start
        t_mid = t_start + 0.5 * (t_end - t_start)
        velocity_mid = model(x_mid, t_mid, local_cond=None, global_cond=global_cond)
        x = x + dt * velocity_mid
    return x


def encode_condition_and_actions(policy, batch):
    """Return visual/state condition and normalized raw actions without an action autoencoder."""
    if not policy.obs_as_global_cond:
        raise ValueError("This evaluator currently expects obs_as_global_cond=True")
    nobs = policy.normalizer.normalize(batch["obs"])
    normalized_actions = policy.normalizer["action"].normalize(batch["action"])
    batch_size = normalized_actions.shape[0]
    encoder_input = dict_apply(
        nobs,
        lambda x: x[:, : policy.n_obs_steps].reshape(-1, *x.shape[2:]),
    )
    global_cond = policy.obs_encoder(encoder_input).reshape(batch_size, -1)
    return global_cond, normalized_actions


def add_action_metrics(metrics: MeanMetrics, prediction, target, policy) -> None:
    batch_size = target.shape[0]
    metrics.add("normalized_mse", F.mse_loss(prediction, target).item(), batch_size)
    metrics.add("normalized_mae", F.l1_loss(prediction, target).item(), batch_size)
    cosine = F.cosine_similarity(prediction.flatten(1), target.flatten(1)).mean()
    metrics.add("cosine", cosine.item(), batch_size)
    prediction_raw = policy.normalizer["action"].unnormalize(prediction)
    target_raw = policy.normalizer["action"].unnormalize(target)
    metrics.add("raw_rmse", F.mse_loss(prediction_raw, target_raw).sqrt().item(), batch_size)


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> dict:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    policy = hydra.utils.instantiate(cfg.policy_config)
    state_key = "ema_model" if cfg.train_config.training_params.use_ema else "model"
    policy.load_state_dict(payload["state_dicts"][state_key])

    dataset = hydra.utils.instantiate(cfg.dataset_config)
    policy.set_normalizer(dataset.get_normalizer())
    policy.to(device).eval()
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    metrics_by_steps = {steps: MeanMetrics() for steps in args.steps}
    seen = 0

    for raw_batch in dataloader:
        if seen >= args.max_samples:
            break
        batch = dataset.postprocess(raw_batch, device)
        remaining = args.max_samples - seen
        if batch["action"].shape[0] > remaining:
            batch = dict_apply(batch, lambda x: x[:remaining])
        condition, actions = encode_condition_and_actions(policy, batch)
        batch_size = actions.shape[0]

        for steps, metrics in metrics_by_steps.items():
            sync(device)
            inverse_start = time.perf_counter()
            source = midpoint_integrate(policy.model, actions, condition, steps, reverse=True)
            sync(device)
            inverse_ms = (time.perf_counter() - inverse_start) * 1000.0

            sync(device)
            forward_start = time.perf_counter()
            reconstruction = midpoint_integrate(policy.model, source, condition, steps, reverse=False)
            sync(device)
            forward_ms = (time.perf_counter() - forward_start) * 1000.0

            add_action_metrics(metrics, reconstruction, actions, policy)
            metrics.add("latent_cycle_mse", F.mse_loss(reconstruction, actions).item(), batch_size)
            metrics.add("source_mean", source.mean().item(), batch_size)
            metrics.add("source_std", source.std().item(), batch_size)
            metrics.add("source_rms", source.square().mean().sqrt().item(), batch_size)
            metrics.add("inverse_ms_per_chunk", inverse_ms / batch_size, batch_size)
            metrics.add("forward_ms_per_chunk", forward_ms / batch_size, batch_size)

        seen += batch_size

    return {
        "checkpoint": str(args.checkpoint),
        "policy_class": type(policy).__name__,
        "action_autoencoder": False,
        "flow_space": "normalized raw action trajectory",
        "action_shape": [policy.horizon, policy.action_dim],
        "num_samples": seen,
        "solver": "explicit_midpoint",
        "model_evaluations_per_step": 2,
        "by_num_steps": {str(steps): metrics_by_steps[steps].result() for steps in args.steps},
    }


def main() -> None:
    args = parse_args()
    result = evaluate(args)
    output = json.dumps(result, indent=2)
    print(output)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")


if __name__ == "__main__":
    main()
