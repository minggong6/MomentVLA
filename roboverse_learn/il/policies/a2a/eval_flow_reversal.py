"""Offline action-chunk flow-reversal diagnostics for a trained A2A checkpoint."""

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
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def encode_batch(policy, batch):
    nobs = policy.normalizer.normalize(batch["obs"])
    nactions = policy.normalizer["action"].normalize(batch["action"])
    batch_size = nactions.shape[0]

    encoder_input = dict_apply(
        nobs,
        lambda x: x[:, : policy.n_obs_steps].reshape(-1, *x.shape[2:]),
    )
    obs_features = policy.obs_encoder(encoder_input).reshape(batch_size, -1)
    obs_latents = policy.obs_projector(obs_features)

    history = nobs["agent_pos"][:, : policy.n_obs_steps]
    history_latents = policy._encode_history_source(history)
    future_start = policy.n_obs_steps - 1
    future = nactions[:, future_start : future_start + policy.n_action_steps]
    action_latents = policy.action_encoder(future)
    return obs_latents, history_latents, future, action_latents


def add_chunk_metrics(metrics: MeanMetrics, prefix: str, prediction, target, policy) -> None:
    batch_size = target.shape[0]
    cosine = F.cosine_similarity(prediction.flatten(1), target.flatten(1)).mean()
    metrics.add(f"{prefix}_normalized_mse", F.mse_loss(prediction, target).item(), batch_size)
    metrics.add(f"{prefix}_normalized_mae", F.l1_loss(prediction, target).item(), batch_size)
    metrics.add(f"{prefix}_cosine", cosine.item(), batch_size)

    prediction_raw = policy.normalizer["action"].unnormalize(prediction)
    target_raw = policy.normalizer["action"].unnormalize(target)
    raw_rmse = torch.sqrt(F.mse_loss(prediction_raw, target_raw))
    metrics.add(f"{prefix}_raw_rmse", raw_rmse.item(), batch_size)


def timed_flow(device, function):
    sync(device)
    start_time = time.perf_counter()
    result = function()
    sync(device)
    return result, (time.perf_counter() - start_time) * 1000.0


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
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

    shared_metrics = MeanMetrics()
    step_metrics = {steps: MeanMetrics() for steps in args.steps}
    seen = 0

    for raw_batch in dataloader:
        if seen >= args.max_samples:
            break
        batch = dataset.postprocess(raw_batch, device)
        remaining = args.max_samples - seen
        if batch["action"].shape[0] > remaining:
            batch = dict_apply(batch, lambda x: x[:remaining])

        obs_latents, history_latents, future, action_latents = encode_batch(policy, batch)
        batch_size = future.shape[0]
        ae_reconstruction = policy.action_decoder(action_latents)
        add_chunk_metrics(shared_metrics, "autoencoder", ae_reconstruction, future, policy)
        shared_metrics.add(
            "history_latent_l2",
            torch.linalg.vector_norm(history_latents, dim=-1).mean().item(),
            batch_size,
        )
        shared_metrics.add(
            "action_latent_l2",
            torch.linalg.vector_norm(action_latents, dim=-1).mean().item(),
            batch_size,
        )

        for steps in args.steps:
            metrics = step_metrics[steps]
            inverted, inverse_ms = timed_flow(
                device,
                lambda: policy.flow_matcher.reverse_sample(
                    policy.flow_net,
                    start=action_latents,
                    num_steps=steps,
                    global_cond=obs_latents,
                ),
            )
            cycled, cycle_ms = timed_flow(
                device,
                lambda: policy.flow_matcher.sample(
                    policy.flow_net,
                    shape=inverted.shape,
                    device=device,
                    start=inverted,
                    num_steps=steps,
                    global_cond=obs_latents,
                ),
            )
            native, native_ms = timed_flow(
                device,
                lambda: policy.flow_matcher.sample(
                    policy.flow_net,
                    shape=history_latents.shape,
                    device=device,
                    start=history_latents,
                    num_steps=steps,
                    global_cond=obs_latents,
                ),
            )
            gaussian_start = torch.randn_like(history_latents)
            gaussian, gaussian_ms = timed_flow(
                device,
                lambda: policy.flow_matcher.sample(
                    policy.flow_net,
                    shape=gaussian_start.shape,
                    device=device,
                    start=gaussian_start,
                    num_steps=steps,
                    global_cond=obs_latents,
                ),
            )

            metrics.add("inverted_vs_history_latent_mse", F.mse_loss(inverted, history_latents).item(), batch_size)
            metrics.add("latent_cycle_mse", F.mse_loss(cycled, action_latents).item(), batch_size)
            metrics.add("inverted_latent_l2", torch.linalg.vector_norm(inverted, dim=-1).mean().item(), batch_size)
            metrics.add(
                "gaussian_latent_l2",
                torch.linalg.vector_norm(gaussian_start, dim=-1).mean().item(),
                batch_size,
            )
            metrics.add("inverse_ms_per_chunk", inverse_ms / batch_size, batch_size)
            metrics.add("cycle_forward_ms_per_chunk", cycle_ms / batch_size, batch_size)
            metrics.add("native_forward_ms_per_chunk", native_ms / batch_size, batch_size)
            metrics.add("gaussian_forward_ms_per_chunk", gaussian_ms / batch_size, batch_size)

            add_chunk_metrics(metrics, "cycle", policy.action_decoder(cycled), future, policy)
            add_chunk_metrics(metrics, "native", policy.action_decoder(native), future, policy)
            add_chunk_metrics(metrics, "gaussian", policy.action_decoder(gaussian), future, policy)

        seen += batch_size

    source_sigma = float(getattr(policy, "source_sigma", 0.0))
    source_semantics = (
        f"history-conditioned Gaussian with sigma={source_sigma}"
        if source_sigma > 0
        else "deterministic encoded history latent"
    )
    return {
        "checkpoint": str(args.checkpoint),
        "policy_class": type(policy).__name__,
        "source_semantics": source_semantics,
        "num_samples": seen,
        "shared": shared_metrics.result(),
        "by_num_steps": {str(steps): step_metrics[steps].result() for steps in args.steps},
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
