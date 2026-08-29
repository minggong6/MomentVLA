"""Two-stage post-training for inversion-supervised Flow Matching policies.

The script consumes an existing ``fm_unet`` checkpoint and the demonstration
dataset recorded in that checkpoint. It can produce three fair ablations:

* ``matched_sft``: extra standard Flow Matching updates;
* ``source_only``: learn inverse-source sampling while freezing the base flow;
* ``joint``: jointly update the learned source and student-visited flow dynamics.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import dill
import hydra
import torch
from omegaconf import open_dict
from torch.utils.data import DataLoader, Dataset, Subset

from roboverse_learn.il.policies.inversion_osd.flow_solver import invert_midpoint, midpoint_rollout
from roboverse_learn.il.policies.inversion_osd.policy import InversionOSDFlowMatchingUnetImagePolicy
from roboverse_learn.il.utils.pytorch_util import dict_apply


class IndexedDataset(Dataset):
    """Attach stable sample indices so inverse sources can be read from a cache."""

    def __init__(self, dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        return index, self.dataset[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--method", choices=["matched_sft", "source_only", "joint"], required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--source-warmup-steps",
        type=int,
        default=500,
        help="Source-only warmup before joint updates; ignored by other methods.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument(
        "--source-learning-rate",
        type=float,
        help="Optional learning rate used for source-only and source-warmup phases.",
    )
    parser.add_argument("--weight-decay", type=float, default=1.0e-6)
    parser.add_argument(
        "--solver-steps",
        type=int,
        help="Finite-step sampler/inverter NFE; defaults to the base checkpoint setting.",
    )
    parser.add_argument(
        "--inversion-method",
        choices=["reverse_midpoint", "fixed_point_midpoint"],
        default="reverse_midpoint",
    )
    parser.add_argument("--fixed-point-iterations", type=int, default=4)
    parser.add_argument("--inverse-cache", type=Path)
    parser.add_argument("--max-cache-samples", type=int)
    parser.add_argument("--source-hidden-dim", type=int, default=512)
    parser.add_argument("--source-temperature", type=float, default=1.0)
    parser.add_argument("--osd-query-points", choices=["midpoint", "both"], default="midpoint")
    parser.add_argument(
        "--osd-target",
        choices=["teacher", "privileged_endpoint"],
        default="teacher",
        help="Use frozen-base velocity targets or the expert-endpoint oracle.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-eval-batches", type=int, default=20)
    parser.add_argument(
        "--train-encoder",
        action="store_true",
        help="Update the observation encoder during joint/SFT post-training (frozen by default).",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def load_base(args: argparse.Namespace, device: torch.device):
    payload = torch.load(
        args.base_checkpoint.open("rb"),
        pickle_module=dill,
        map_location="cpu",
    )
    cfg = payload["cfg"]
    policy = hydra.utils.instantiate(cfg.policy_config)
    if type(policy).__name__ != "FlowMatchingUnetImagePolicy":
        raise TypeError(
            "posttrain currently accepts an fm_unet base checkpoint, got "
            f"{type(policy).__module__}.{type(policy).__name__}",
        )
    use_ema = bool(cfg.train_config.training_params.use_ema)
    state_key = "ema_model" if use_ema and "ema_model" in payload["state_dicts"] else "model"
    base_state = payload["state_dicts"][state_key]
    policy.load_state_dict(base_state)
    dataset = hydra.utils.instantiate(cfg.dataset_config)
    policy.set_normalizer(dataset.get_normalizer())
    if args.solver_steps is None:
        args.solver_steps = policy.num_inference_steps
    if args.solver_steps is None:
        raise ValueError("base checkpoint does not define num_inference_steps; pass --solver-steps")
    policy.num_inference_steps = args.solver_steps
    policy.to(device).eval()
    if not getattr(policy, "obs_as_global_cond", False):
        raise ValueError("Inversion OSD post-training currently requires obs_as_global_cond=True")
    return payload, cfg, policy, base_state, dataset


def encode_condition_and_target(policy, batch) -> Tuple[torch.Tensor, torch.Tensor]:
    normalized_obs = policy.normalizer.normalize(batch["obs"])
    target = policy.normalizer["action"].normalize(batch["action"])
    batch_size = target.shape[0]
    encoder_input = dict_apply(
        normalized_obs,
        lambda x: x[:, : policy.n_obs_steps].reshape(-1, *x.shape[2:]),
    )
    condition = policy.obs_encoder(encoder_input).reshape(batch_size, -1)
    return condition, target


def checkpoint_identity(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
    }


@torch.no_grad()
def build_inverse_cache(
    args: argparse.Namespace,
    base_policy,
    dataset,
    device: torch.device,
    cache_path: Path,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    num_samples = len(dataset)
    if args.max_cache_samples is not None:
        num_samples = min(num_samples, args.max_cache_samples)
    expected_metadata = {
        "cache_version": 2,
        "base_checkpoint": checkpoint_identity(args.base_checkpoint),
        "num_samples": num_samples,
        "solver_steps": args.solver_steps,
        "inversion_method": args.inversion_method,
        "fixed_point_iterations": args.fixed_point_iterations,
        "horizon": base_policy.horizon,
        "action_dim": base_policy.action_dim,
    }
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu")
        if cached.get("metadata") == expected_metadata and "trajectories" in cached:
            return cached["sources"], cached["trajectories"], cached["metrics"]

    indexed = Subset(IndexedDataset(dataset), range(num_samples))
    loader = DataLoader(
        indexed,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    sources = torch.empty(num_samples, base_policy.horizon, base_policy.action_dim)
    trajectories = torch.empty(
        num_samples,
        args.solver_steps + 1,
        base_policy.horizon,
        base_policy.action_dim,
    )
    squared_error_sum = 0.0
    absolute_error_max = 0.0
    element_count = 0
    source_square_sum = 0.0
    source_element_count = 0
    base_policy.eval()

    def velocity(state, timestep, condition):
        return base_policy.model(
            state,
            timestep,
            local_cond=None,
            global_cond=condition,
        )

    started = time.perf_counter()
    for indices, raw_batch in loader:
        batch = dataset.postprocess(raw_batch, device)
        condition, target = encode_condition_and_target(base_policy, batch)
        if args.inversion_method == "fixed_point_midpoint":
            inverse_source, inverse_trajectory = invert_midpoint(
                velocity,
                target,
                condition,
                args.solver_steps,
                fixed_point_iterations=args.fixed_point_iterations,
                return_trajectory=True,
            )
        else:
            _, reverse_trace = midpoint_rollout(
                velocity,
                target,
                condition,
                args.solver_steps,
                reverse=True,
                return_trace=True,
            )
            inverse_trajectory = list(reversed(reverse_trace.endpoints))
            inverse_source = inverse_trajectory[0]
        reconstruction = midpoint_rollout(
            velocity,
            inverse_source,
            condition,
            args.solver_steps,
        )
        error = reconstruction - target
        sources[indices.long()] = inverse_source.cpu()
        squared_error_sum += float(error.square().sum())
        absolute_error_max = max(absolute_error_max, float(error.abs().max()))
        element_count += error.numel()
        source_square_sum += float(inverse_source.square().sum())
        source_element_count += inverse_source.numel()
        trajectories[indices.long()] = torch.stack(inverse_trajectory, dim=1).cpu()

    metrics = {
        "cycle_rmse": (squared_error_sum / max(element_count, 1)) ** 0.5,
        "cycle_max_abs": absolute_error_max,
        "source_rms": (source_square_sum / max(source_element_count, 1)) ** 0.5,
        "trajectory_shape": list(trajectories.shape),
        "runtime_seconds": time.perf_counter() - started,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "metadata": expected_metadata,
            "metrics": metrics,
            "sources": sources,
            "trajectories": trajectories,
        },
        cache_path,
    )
    return sources, trajectories, metrics


def make_inversion_policy(args, cfg, base_state, dataset, device, teacher_model=None):
    policy_cfg = copy.deepcopy(cfg.policy_config)
    with open_dict(policy_cfg):
        policy_cfg._target_ = (
            "roboverse_learn.il.policies.inversion_osd.policy."
            "InversionOSDFlowMatchingUnetImagePolicy"
        )
        policy_cfg.num_inference_steps = args.solver_steps
        policy_cfg.source_hidden_dim = args.source_hidden_dim
        policy_cfg.source_temperature = args.source_temperature
        policy_cfg.posttrain_stage = args.method
        policy_cfg.inference_source = "learned"
        policy_cfg.osd_query_points = args.osd_query_points
        policy_cfg.osd_target = args.osd_target
    policy: InversionOSDFlowMatchingUnetImagePolicy = hydra.utils.instantiate(policy_cfg)
    transfer = policy.load_base_state_dict(base_state)
    policy.set_normalizer(dataset.get_normalizer())
    policy.to(device)
    if teacher_model is not None:
        policy.set_teacher_model(teacher_model)
    return policy, policy_cfg, transfer


def configure_matched_sft(policy, *, train_encoder: bool) -> None:
    policy.requires_grad_(True)
    if not train_encoder:
        policy.obs_encoder.requires_grad_(False)
        policy.obs_encoder.eval()


@torch.no_grad()
def evaluate_action_fit(
    policy,
    dataset,
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
    max_batches: int,
    seed: int,
) -> Dict[str, float]:
    if len(dataset) == 0 or max_batches <= 0:
        return {}
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    policy.eval()
    set_seed(seed)
    full_square_sum = 0.0
    full_elements = 0
    chunk_rmse_sum = 0.0
    chunks = 0
    for batch_index, raw_batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        batch = dataset.postprocess(raw_batch, device)
        prediction = policy.predict_action(batch["obs"])
        full_prediction = prediction["action_pred"]
        full_target = batch["action"][:, : full_prediction.shape[1]]
        full_error = full_prediction - full_target
        full_square_sum += float(full_error.square().sum())
        full_elements += full_error.numel()

        start = policy.n_obs_steps - 1
        end = start + policy.n_action_steps
        chunk_target = batch["action"][:, start:end]
        chunk_error = prediction["action"] - chunk_target
        per_chunk_rmse = chunk_error.square().mean(dim=(1, 2)).sqrt()
        chunk_rmse_sum += float(per_chunk_rmse.sum())
        chunks += per_chunk_rmse.numel()
    return {
        "full_trajectory_rmse": (full_square_sum / max(full_elements, 1)) ** 0.5,
        "executed_chunk_mean_rmse": chunk_rmse_sum / max(chunks, 1),
        "num_chunks": chunks,
    }


def train_policy(
    args: argparse.Namespace,
    policy,
    dataset,
    device: torch.device,
    inverse_sources: Optional[torch.Tensor],
    *,
    steps: int,
    phase: str,
) -> list:
    num_samples = len(dataset) if inverse_sources is None else inverse_sources.shape[0]
    indexed = Subset(IndexedDataset(dataset), range(num_samples))
    loader = DataLoader(
        indexed,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    learning_rate = args.learning_rate
    if phase in {"source_only", "source_warmup"} and args.source_learning_rate is not None:
        learning_rate = args.source_learning_rate
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=args.weight_decay,
    )
    policy.train()
    if not args.train_encoder:
        policy.obs_encoder.eval()
    iterator = iter(loader)
    history = []
    for step in range(1, steps + 1):
        try:
            indices, raw_batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            indices, raw_batch = next(iterator)
        batch = dataset.postprocess(raw_batch, device)
        if inverse_sources is not None:
            batch["inverse_source"] = inverse_sources[indices.long()].to(device, non_blocking=True)
        loss = policy.compute_loss(batch)
        optimizer.zero_grad()
        loss.backward()
        if args.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(parameters, args.gradient_clip)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == steps:
            record = {"phase": phase, "step": step, "loss": float(loss.detach())}
            if hasattr(policy, "last_metrics"):
                record.update(policy.last_metrics)
            history.append(record)
            print(json.dumps(record, sort_keys=True))
    return history


def cpu_state_dict(module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def build_output_config(args, cfg, policy_cfg):
    output_cfg = copy.deepcopy(cfg)
    with open_dict(output_cfg):
        output_cfg.policy_config = policy_cfg
        output_cfg.policy_name = "fm_unet" if args.method == "matched_sft" else "inversion_osd_fm_unet"
        output_cfg.train_config.training_params.use_ema = False
        output_cfg.train_config.training_params.freeze_encoder = not args.train_encoder
        output_cfg.inversion_osd_posttrain = {
            "base_checkpoint": str(args.base_checkpoint.resolve()),
            "method": args.method,
            "steps": args.steps,
            "source_warmup_steps": args.source_warmup_steps if args.method == "joint" else 0,
            "solver_steps": args.solver_steps,
            "inversion_method": args.inversion_method,
            "osd_target": args.osd_target,
        }
    return output_cfg


def save_checkpoint(args, cfg, policy) -> None:
    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cfg": cfg,
        "state_dicts": {"model": cpu_state_dict(policy)},
        "pickles": {
            "global_step": dill.dumps(args.steps),
            "epoch": dill.dumps(0),
            "_output_dir": dill.dumps(str(args.output_checkpoint.parent.parent)),
        },
    }
    torch.save(payload, args.output_checkpoint.open("wb"), pickle_module=dill)


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if args.steps <= 0:
        raise ValueError(f"steps must be positive, got {args.steps}")
    if args.source_warmup_steps < 0:
        raise ValueError(
            f"source_warmup_steps must be non-negative, got {args.source_warmup_steps}",
        )
    set_seed(args.seed)
    device = resolve_device(args.device)
    _, cfg, base_policy, base_state, dataset = load_base(args, device)
    if args.solver_steps <= 0:
        raise ValueError(f"solver_steps must be positive, got {args.solver_steps}")
    if args.max_cache_samples is not None and args.max_cache_samples <= 0:
        raise ValueError(
            f"max_cache_samples must be positive, got {args.max_cache_samples}",
        )
    validation_dataset = dataset.get_validation_dataset()
    if len(validation_dataset) == 0:
        validation_dataset = dataset
    baseline_metrics = evaluate_action_fit(
        base_policy,
        validation_dataset,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_eval_batches,
        seed=args.seed + 1000,
    )
    set_seed(args.seed + 1)

    inverse_sources = None
    inverse_trajectories = None
    teacher_model = None
    cache_metrics: Dict[str, Any] = {}
    transfer: Dict[str, Any] = {}
    if args.method == "matched_sft":
        policy = base_policy
        policy_cfg = copy.deepcopy(cfg.policy_config)
        with open_dict(policy_cfg):
            policy_cfg.num_inference_steps = args.solver_steps
        configure_matched_sft(policy, train_encoder=args.train_encoder)
    else:
        cache_path = args.inverse_cache
        if cache_path is None:
            cache_path = args.output_checkpoint.with_suffix(".inverse_cache.pt")
        inverse_sources, _, cache_metrics = build_inverse_cache(
            args,
            base_policy,
            dataset,
            device,
            cache_path,
        )
        # Keep a frozen copy of the base velocity field for true OSD targets.
        # The observation encoder is shared with the student and frozen by
        # default, so only the action model needs to be duplicated.
        if args.method == "joint" and args.osd_target == "teacher":
            teacher_model = copy.deepcopy(base_policy.model).to(device).eval()
            teacher_model.requires_grad_(False)
        # The frozen reference is only needed for inversion. Releasing it before
        # constructing the student avoids holding two full image policies on GPU
        # throughout post-training, which is important for large FM backbones.
        base_policy.to("cpu")
        del base_policy
        if device.type == "cuda":
            torch.cuda.empty_cache()
        policy, policy_cfg, transfer = make_inversion_policy(
            args,
            cfg,
            base_state,
            dataset,
            device,
            teacher_model=teacher_model,
        )
        policy.configure_trainable_parameters(freeze_encoder=not args.train_encoder)

    started = time.perf_counter()
    warmup_history = []
    if args.method == "joint" and args.source_warmup_steps > 0:
        policy.set_posttrain_stage("source_only")
        policy.configure_trainable_parameters(freeze_encoder=not args.train_encoder)
        warmup_history = train_policy(
            args,
            policy,
            dataset,
            device,
            inverse_sources,
            steps=args.source_warmup_steps,
            phase="source_warmup",
        )
        policy.set_posttrain_stage("joint")
        policy.configure_trainable_parameters(freeze_encoder=not args.train_encoder)
    posttrain_history = train_policy(
        args,
        policy,
        dataset,
        device,
        inverse_sources,
        steps=args.steps,
        phase=args.method,
    )
    train_seconds = time.perf_counter() - started
    post_metrics = evaluate_action_fit(
        policy,
        validation_dataset,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_eval_batches,
        seed=args.seed + 1000,
    )
    if hasattr(policy, "clear_teacher_model"):
        policy.clear_teacher_model()
    del teacher_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    output_cfg = build_output_config(args, cfg, policy_cfg)
    save_checkpoint(args, output_cfg, policy)
    result = {
        "base_checkpoint": str(args.base_checkpoint),
        "output_checkpoint": str(args.output_checkpoint),
        "method": args.method,
        "device": str(device),
        "num_train_samples": len(dataset) if inverse_sources is None else inverse_sources.shape[0],
        "inverse_cache_metrics": cache_metrics,
        "base_transfer": transfer,
        "baseline_validation": baseline_metrics,
        "posttrain_validation": post_metrics,
        "training_seconds": train_seconds,
        "history": {
            "source_warmup": warmup_history,
            "posttrain": posttrain_history,
        },
    }
    metrics_path = args.output_checkpoint.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    args = parse_args()
    result = run(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
