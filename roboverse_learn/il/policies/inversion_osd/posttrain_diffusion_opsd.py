"""DiffusionOPSD-style offline post-training for action Flow policies.

Each outer iteration freezes a behavior snapshot, rolls it out on a demonstration
condition, fits the student for a finite number of inner updates on those fixed
queries, and then refreshes the behavior snapshot with an EMA update.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import dill
import hydra
import torch
from omegaconf import open_dict
from torch import nn
from torch.utils.data import DataLoader, Subset

from roboverse_learn.il.policies.inversion_osd.diffusion_opsd_policy import (
    DiffusionOPSDFlowMatchingUnetImagePolicy,
)
from roboverse_learn.il.policies.inversion_osd.posttrain import (
    IndexedDataset,
    encode_condition_and_target,
    evaluate_action_fit,
    load_base,
    resolve_device,
    set_seed,
)
from roboverse_learn.il.policies.inversion_osd.posttrain_strict_opsd import (
    build_reference_cache,
    checkpoint_identity,
    cpu_state_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--source-init-checkpoint", type=Path)
    parser.add_argument("--outer-steps", type=int, default=100)
    parser.add_argument("--inner-steps", type=int, default=5)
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
    parser.add_argument("--max-correction-norm", type=float, default=0.5)
    parser.add_argument("--behavior-ema-decay", type=float, default=0.995)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-eval-batches", type=int, default=20)
    return parser.parse_args()


def _ema_update(target: nn.Module, source: nn.Module, decay: float) -> None:
    """Update a behavior snapshot without creating an autograd graph."""
    with torch.no_grad():
        target_state = target.state_dict()
        source_state = source.state_dict()
        if target_state.keys() != source_state.keys():
            raise ValueError("behavior and student state dictionaries must have identical keys")
        for key, target_value in target_state.items():
            source_value = source_state[key].to(device=target_value.device, dtype=target_value.dtype)
            if torch.is_floating_point(target_value):
                target_value.mul_(decay).add_(source_value, alpha=1.0 - decay)
            else:
                target_value.copy_(source_value)


def _make_policy(args, cfg, base_state, dataset, device):
    policy_cfg = copy.deepcopy(cfg.policy_config)
    with open_dict(policy_cfg):
        policy_cfg._target_ = (
            "roboverse_learn.il.policies.inversion_osd.diffusion_opsd_policy."
            "DiffusionOPSDFlowMatchingUnetImagePolicy"
        )
        policy_cfg.num_inference_steps = args.solver_steps
        policy_cfg.source_num_inference_steps = args.source_solver_steps
        policy_cfg.posttrain_stage = "joint"
        policy_cfg.inference_source = "learned"
        policy_cfg.behavior_source = "learned"
        policy_cfg.correction_gain = args.correction_gain
        policy_cfg.max_correction_norm = args.max_correction_norm
    policy: DiffusionOPSDFlowMatchingUnetImagePolicy = hydra.utils.instantiate(policy_cfg)
    transfer = policy.load_base_state_dict(base_state)
    source_init_tensors = 0
    if args.source_init_checkpoint is not None:
        payload = torch.load(
            args.source_init_checkpoint.open("rb"),
            pickle_module=dill,
            map_location="cpu",
        )
        source_state = payload["state_dicts"]["model"]
        source_init_tensors = policy.load_source_state_dict(source_state)
    policy.set_normalizer(dataset.get_normalizer())
    policy.to(device)
    policy.configure_trainable_parameters(freeze_encoder=True)
    return policy, policy_cfg, transfer, source_init_tensors


def _make_optimizer(args, policy):
    source_parameters = [p for p in policy.source_model.parameters() if p.requires_grad]
    action_parameters = [p for p in policy.model.parameters() if p.requires_grad]
    groups = []
    if source_parameters:
        groups.append({"params": source_parameters, "lr": args.source_learning_rate})
    if action_parameters:
        groups.append({"params": action_parameters, "lr": args.action_learning_rate})
    if not groups:
        raise ValueError("DiffusionOPSD has no trainable parameters")
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def _next_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def train(
    args,
    policy: DiffusionOPSDFlowMatchingUnetImagePolicy,
    behavior: DiffusionOPSDFlowMatchingUnetImagePolicy,
    teacher_model: nn.Module,
    dataset,
    reference: Dict[str, torch.Tensor],
    device: torch.device,
):
    num_samples = reference["inverse_sources"].shape[0]
    indexed = Subset(IndexedDataset(dataset), range(num_samples))
    loader = DataLoader(
        indexed,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    iterator = iter(loader)
    optimizer = _make_optimizer(args, policy)
    trainable = [p for group in optimizer.param_groups for p in group["params"]]
    policy.train()
    policy.obs_encoder.eval()
    behavior.eval()
    teacher_model.eval()
    history = []

    for outer_step in range(1, args.outer_steps + 1):
        (indices, raw_batch), iterator = _next_batch(iterator, loader)
        batch = dataset.postprocess(raw_batch, device)
        condition, _ = encode_condition_and_target(policy, batch)
        index = indices.long()
        inverse_source = reference["inverse_sources"][index].to(device)
        reference_endpoints = reference["endpoints"][index].to(device)
        reference_midpoints = reference["midpoints"][index].to(device)
        with torch.no_grad():
            behavior_rollout = behavior.collect_behavior_rollout(condition)

        with torch.no_grad():
            before_loss, before_diag = policy.compute_behavior_loss(
                condition,
                inverse_source,
                reference_endpoints,
                reference_midpoints,
                teacher_model,
                behavior_rollout,
            )

        policy.train()
        for _ in range(args.inner_steps):
            loss, diagnostics = policy.compute_behavior_loss(
                condition,
                inverse_source,
                reference_endpoints,
                reference_midpoints,
                teacher_model,
                behavior_rollout,
            )
            optimizer.zero_grad()
            loss.backward()
            if args.gradient_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable, args.gradient_clip)
            optimizer.step()

        with torch.no_grad():
            after_loss, after_diag = policy.compute_behavior_loss(
                condition,
                inverse_source,
                reference_endpoints,
                reference_midpoints,
                teacher_model,
                behavior_rollout,
            )
            _ema_update(behavior, policy, args.behavior_ema_decay)
            pre = float(before_loss)
            post = float(after_loss)
            record = {
                "outer_step": outer_step,
                "student_updates": outer_step * args.inner_steps,
                "pre_fit_loss": pre,
                "post_fit_loss": post,
                "realized_loss_reduction": pre - post,
                "realized_fraction": (pre - post) / max(abs(pre), 1.0e-8),
                "action_loss": float(after_diag["action_loss"]),
                "source_loss": float(after_diag["source_loss"]),
                "target_correction_rms": float(after_diag["raw_correction_rms"]),
                "bounded_correction_rms": float(after_diag["realized_correction_rms"]),
                "target_rms": float(after_diag["target_rms"]),
                "teacher_rms": float(after_diag["teacher_rms"]),
                "behavior_action_loss_before": float(before_diag["action_loss"]),
                "behavior_source_endpoint_rmse": float(
                    (behavior_rollout["source"] - inverse_source).square().mean().sqrt(),
                ),
            }
        if outer_step == 1 or outer_step % args.log_every == 0 or outer_step == args.outer_steps:
            history.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
    return history


def _build_output_config(args, cfg, policy_cfg):
    output_cfg = copy.deepcopy(cfg)
    with open_dict(output_cfg):
        output_cfg.policy_config = policy_cfg
        output_cfg.policy_name = "diffusion_opsd_fm_unet"
        output_cfg.train_config.training_params.use_ema = False
        output_cfg.train_config.training_params.freeze_encoder = True
        output_cfg.diffusion_opsd_posttrain = {
            "base_checkpoint": str(args.base_checkpoint.resolve()),
            "outer_steps": args.outer_steps,
            "inner_steps": args.inner_steps,
            "behavior_ema_decay": args.behavior_ema_decay,
            "correction_gain": args.correction_gain,
            "max_correction_norm": args.max_correction_norm,
            "target": "frozen_behavior_queries_with_bounded_privileged_correction",
        }
    return output_cfg


def _save_checkpoint(args, cfg, policy):
    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cfg": cfg,
        "state_dicts": {"model": cpu_state_dict(policy)},
        "pickles": {
            "global_step": dill.dumps(args.outer_steps * args.inner_steps),
            "epoch": dill.dumps(0),
            "_output_dir": dill.dumps(str(args.output_checkpoint.parent.parent)),
        },
    }
    torch.save(payload, args.output_checkpoint.open("wb"), pickle_module=dill)


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if args.outer_steps <= 0 or args.inner_steps <= 0:
        raise ValueError("outer_steps and inner_steps must be positive")
    if args.behavior_ema_decay < 0.0 or args.behavior_ema_decay >= 1.0:
        raise ValueError("behavior_ema_decay must be in [0, 1)")
    if args.max_correction_norm <= 0.0:
        raise ValueError("max_correction_norm must be positive")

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

    cache_path = args.reference_cache or args.output_checkpoint.with_suffix(".reference_cache.pt")
    reference, cache_metrics = build_reference_cache(
        args,
        base_policy,
        dataset,
        device,
        cache_path,
    )
    teacher_model = base_policy.model
    teacher_model.requires_grad_(False).eval()
    base_policy.model = nn.Identity()
    base_policy.to("cpu")
    teacher_model.to(device)
    del base_policy
    if device.type == "cuda":
        torch.cuda.empty_cache()

    set_seed(args.seed + 1)
    policy, policy_cfg, transfer, source_init_tensors = _make_policy(
        args,
        cfg,
        base_state,
        dataset,
        device,
    )
    behavior = copy.deepcopy(policy).to(device).eval()
    behavior.requires_grad_(False)
    started = time.perf_counter()
    history = train(args, policy, behavior, teacher_model, dataset, reference, device)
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
    output_cfg = _build_output_config(args, cfg, policy_cfg)
    _save_checkpoint(args, output_cfg, policy)
    result = {
        "base_checkpoint": str(args.base_checkpoint),
        "output_checkpoint": str(args.output_checkpoint),
        "method": "diffusion_opsd",
        "device": str(device),
        "num_train_samples": reference["inverse_sources"].shape[0],
        "reference_cache_metrics": cache_metrics,
        "base_transfer": transfer,
        "source_init_tensors": source_init_tensors,
        "baseline_validation": baseline_metrics,
        "posttrain_validation": posttrain_metrics,
        "training_seconds": training_seconds,
        "history": history,
        "config": {
            "outer_steps": args.outer_steps,
            "inner_steps": args.inner_steps,
            "behavior_ema_decay": args.behavior_ema_decay,
            "correction_gain": args.correction_gain,
            "max_correction_norm": args.max_correction_norm,
        },
        "base_identity": checkpoint_identity(args.base_checkpoint),
    }
    args.output_checkpoint.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    result = run(parse_args())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
