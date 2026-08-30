"""Strict inversion-source cold start and on-policy self-distillation."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import dill
import hydra
import torch
from omegaconf import open_dict
from torch import nn
from torch.utils.data import DataLoader, Subset

from roboverse_learn.il.policies.inversion_osd.flow_solver import invert_midpoint, midpoint_rollout
from roboverse_learn.il.policies.inversion_osd.posttrain import (
    IndexedDataset,
    checkpoint_identity,
    cpu_state_dict,
    encode_condition_and_target,
    evaluate_action_fit,
    load_base,
    resolve_device,
    set_seed,
)
from roboverse_learn.il.policies.inversion_osd.strict_opsd_policy import (
    StrictInversionOPSDFlowMatchingUnetImagePolicy,
)


REFERENCE_CACHE_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--method", choices=["source_only", "opsd_only", "joint"], required=True)
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--source-init-checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--action-learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--source-learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-6)
    parser.add_argument("--solver-steps", type=int, default=4)
    parser.add_argument("--source-solver-steps", type=int, default=2)
    parser.add_argument("--fixed-point-iterations", type=int, default=12)
    parser.add_argument("--max-cache-samples", type=int)
    parser.add_argument("--max-cycle-rmse", type=float, default=0.05)
    parser.add_argument("--cache-log-every", type=int, default=100)
    parser.add_argument("--correction-gain", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-eval-batches", type=int, default=20)
    return parser.parse_args()


@torch.no_grad()
def build_reference_cache(
    args: argparse.Namespace,
    base_policy,
    dataset,
    device: torch.device,
    cache_path: Path,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Cache exact inverse sources and their frozen-teacher midpoint traces."""
    num_samples = len(dataset)
    if args.max_cache_samples is not None:
        num_samples = min(num_samples, args.max_cache_samples)
    metadata = {
        "version": REFERENCE_CACHE_VERSION,
        "base_checkpoint": checkpoint_identity(args.base_checkpoint),
        "num_samples": num_samples,
        "solver_steps": args.solver_steps,
        "fixed_point_iterations": args.fixed_point_iterations,
        "horizon": base_policy.horizon,
        "action_dim": base_policy.action_dim,
    }
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu")
        if cached.get("metadata") == metadata:
            metrics = cached["metrics"]
            if metrics["cycle_rmse"] > args.max_cycle_rmse:
                raise RuntimeError(
                    f"cached inversion cycle RMSE {metrics['cycle_rmse']:.6f} exceeds "
                    f"limit {args.max_cycle_rmse:.6f}",
                )
            return cached["reference"], metrics

    indexed = Subset(IndexedDataset(dataset), range(num_samples))
    loader = DataLoader(
        indexed,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    shape = (num_samples, base_policy.horizon, base_policy.action_dim)
    inverse_sources = torch.empty(shape)
    endpoints = torch.empty((num_samples, args.solver_steps + 1, *shape[1:]))
    midpoints = torch.empty((num_samples, args.solver_steps, *shape[1:]))

    squared_error_sum = 0.0
    max_absolute_error = 0.0
    element_count = 0
    source_square_sum = 0.0
    started = time.perf_counter()
    base_policy.eval()

    def teacher_velocity(state, timestep, condition):
        return base_policy.model(
            state,
            timestep,
            local_cond=None,
            global_cond=condition,
        )

    for batch_index, (indices, raw_batch) in enumerate(loader, start=1):
        batch = dataset.postprocess(raw_batch, device)
        condition, target = encode_condition_and_target(base_policy, batch)
        inverse_source = invert_midpoint(
            teacher_velocity,
            target,
            condition,
            args.solver_steps,
            fixed_point_iterations=args.fixed_point_iterations,
        )
        reconstruction, trace = midpoint_rollout(
            teacher_velocity,
            inverse_source,
            condition,
            args.solver_steps,
            return_trace=True,
        )
        if not torch.isfinite(inverse_source).all() or not torch.isfinite(reconstruction).all():
            raise RuntimeError("non-finite values encountered while building the inverse reference cache")

        index = indices.long()
        inverse_sources[index] = inverse_source.cpu()
        endpoints[index] = torch.stack(trace.endpoints, dim=1).cpu()
        midpoints[index] = torch.stack(trace.midpoint_states, dim=1).cpu()
        error = reconstruction - target
        squared_error_sum += float(error.square().sum())
        max_absolute_error = max(max_absolute_error, float(error.abs().max()))
        element_count += error.numel()
        source_square_sum += float(inverse_source.square().sum())
        if args.cache_log_every > 0 and batch_index % args.cache_log_every == 0:
            processed = min(batch_index * args.batch_size, num_samples)
            running_rmse = (squared_error_sum / max(element_count, 1)) ** 0.5
            print(
                json.dumps(
                    {
                        "cache_samples": processed,
                        "cache_total": num_samples,
                        "cycle_rmse": running_rmse,
                        "elapsed_seconds": time.perf_counter() - started,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    metrics = {
        "cycle_rmse": (squared_error_sum / max(element_count, 1)) ** 0.5,
        "cycle_max_abs": max_absolute_error,
        "source_rms": (source_square_sum / max(inverse_sources.numel(), 1)) ** 0.5,
        "runtime_seconds": time.perf_counter() - started,
        "num_samples": num_samples,
    }
    if metrics["cycle_rmse"] > args.max_cycle_rmse:
        raise RuntimeError(
            f"inversion cycle RMSE {metrics['cycle_rmse']:.6f} exceeds "
            f"limit {args.max_cycle_rmse:.6f}; refusing to train on invalid references",
        )

    reference = {
        "inverse_sources": inverse_sources,
        "endpoints": endpoints,
        "midpoints": midpoints,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"metadata": metadata, "metrics": metrics, "reference": reference},
        cache_path,
    )
    return reference, metrics


def make_policy(args, cfg, base_state, dataset, device):
    policy_cfg = copy.deepcopy(cfg.policy_config)
    with open_dict(policy_cfg):
        policy_cfg._target_ = (
            "roboverse_learn.il.policies.inversion_osd.strict_opsd_policy."
            "StrictInversionOPSDFlowMatchingUnetImagePolicy"
        )
        policy_cfg.num_inference_steps = args.solver_steps
        policy_cfg.source_num_inference_steps = args.source_solver_steps
        policy_cfg.posttrain_stage = args.method
        policy_cfg.inference_source = "learned" if args.method in {"source_only", "joint"} else "gaussian"
        policy_cfg.correction_gain = args.correction_gain
    policy: StrictInversionOPSDFlowMatchingUnetImagePolicy = hydra.utils.instantiate(policy_cfg)
    transfer = policy.load_base_state_dict(base_state)
    source_init_tensors = 0
    if args.source_init_checkpoint is not None:
        source_payload = torch.load(
            args.source_init_checkpoint.open("rb"),
            pickle_module=dill,
            map_location="cpu",
        )
        source_init_tensors = policy.load_source_state_dict(source_payload["state_dicts"]["model"])
    policy.set_normalizer(dataset.get_normalizer())
    policy.to(device)
    policy.configure_trainable_parameters(freeze_encoder=True)
    return policy, policy_cfg, transfer, source_init_tensors


def make_optimizer(args, policy):
    parameter_groups = []
    source_parameters = [parameter for parameter in policy.source_model.parameters() if parameter.requires_grad]
    action_parameters = [parameter for parameter in policy.model.parameters() if parameter.requires_grad]
    if source_parameters:
        parameter_groups.append({"params": source_parameters, "lr": args.source_learning_rate})
    if action_parameters:
        parameter_groups.append({"params": action_parameters, "lr": args.action_learning_rate})
    if not parameter_groups:
        raise ValueError("strict OPSD post-training has no trainable parameters")
    return torch.optim.AdamW(parameter_groups, weight_decay=args.weight_decay)


def train(
    args,
    policy,
    teacher_model: Optional[nn.Module],
    dataset,
    reference,
    device,
):
    num_samples = reference["inverse_sources"].shape[0]
    indexed = Subset(IndexedDataset(dataset), range(num_samples))
    loader = DataLoader(
        indexed,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    optimizer = make_optimizer(args, policy)
    trainable = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    policy.train()
    policy.obs_encoder.eval()
    if teacher_model is not None:
        teacher_model.eval()
    iterator = iter(loader)
    history = []

    for step in range(1, args.steps + 1):
        try:
            indices, raw_batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            indices, raw_batch = next(iterator)
        batch = dataset.postprocess(raw_batch, device)
        index = indices.long()
        loss = policy.compute_strict_loss(
            batch,
            reference["inverse_sources"][index],
            reference["endpoints"][index],
            reference["midpoints"][index],
            teacher_model,
        )
        optimizer.zero_grad()
        loss.backward()
        if args.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable, args.gradient_clip)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            record = {"step": step, "loss": float(loss.detach()), **policy.last_metrics}
            history.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
    return history


def build_output_config(args, cfg, policy_cfg):
    output_cfg = copy.deepcopy(cfg)
    with open_dict(output_cfg):
        output_cfg.policy_config = policy_cfg
        output_cfg.policy_name = "strict_inversion_opsd_fm_unet"
        output_cfg.train_config.training_params.use_ema = False
        output_cfg.train_config.training_params.freeze_encoder = True
        output_cfg.strict_inversion_opsd_posttrain = {
            "base_checkpoint": str(args.base_checkpoint.resolve()),
            "method": args.method,
            "steps": args.steps,
            "action_solver_steps": args.solver_steps,
            "source_solver_steps": args.source_solver_steps,
            "fixed_point_iterations": args.fixed_point_iterations,
            "correction_gain": args.correction_gain,
            "source_init_checkpoint": (
                str(args.source_init_checkpoint.resolve()) if args.source_init_checkpoint is not None else None
            ),
            "loss": "mean_source_and_action_privileged_on_policy_velocity_mse",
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


def detach_teacher_model(base_policy, method: str, device: torch.device) -> Optional[nn.Module]:
    if method == "source_only":
        base_policy.to("cpu")
        return None
    teacher_model = base_policy.model
    teacher_model.requires_grad_(False).eval()
    base_policy.model = nn.Identity()
    base_policy.to("cpu")
    teacher_model.to(device)
    return teacher_model


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if args.steps <= 0 or args.solver_steps <= 0 or args.source_solver_steps <= 0:
        raise ValueError("training and solver step counts must be positive")
    if args.fixed_point_iterations <= 0:
        raise ValueError("fixed_point_iterations must be positive")
    if args.method != "joint" and args.source_init_checkpoint is not None:
        raise ValueError("--source-init-checkpoint is only valid for joint training")

    set_seed(args.seed)
    device = resolve_device(args.device)
    _, cfg, base_policy, base_state, dataset = load_base(args, device)
    base_policy.num_inference_steps = args.solver_steps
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

    cache_path = args.reference_cache
    if cache_path is None:
        cache_path = args.output_checkpoint.with_suffix(".reference_cache.pt")
    reference, cache_metrics = build_reference_cache(
        args,
        base_policy,
        dataset,
        device,
        cache_path,
    )
    teacher_model = detach_teacher_model(base_policy, args.method, device)
    del base_policy
    if device.type == "cuda":
        torch.cuda.empty_cache()

    set_seed(args.seed + 1)
    policy, policy_cfg, transfer, source_init_tensors = make_policy(
        args,
        cfg,
        base_state,
        dataset,
        device,
    )
    started = time.perf_counter()
    history = train(args, policy, teacher_model, dataset, reference, device)
    training_seconds = time.perf_counter() - started
    posttrain_metrics = evaluate_action_fit(
        policy,
        validation_dataset,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_eval_batches,
        seed=args.seed + 1000,
    )
    output_cfg = build_output_config(args, cfg, policy_cfg)
    save_checkpoint(args, output_cfg, policy)
    result = {
        "base_checkpoint": str(args.base_checkpoint),
        "output_checkpoint": str(args.output_checkpoint),
        "method": args.method,
        "device": str(device),
        "num_train_samples": reference["inverse_sources"].shape[0],
        "reference_cache_metrics": cache_metrics,
        "base_transfer": transfer,
        "source_init_tensors": source_init_tensors,
        "baseline_validation": baseline_metrics,
        "posttrain_validation": posttrain_metrics,
        "training_seconds": training_seconds,
        "history": history,
    }
    args.output_checkpoint.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    result = run(parse_args())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
