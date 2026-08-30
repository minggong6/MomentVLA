"""Pure DiffusionOPSD-style offline post-training for Flow Matching policies.

The script has no inverse-action cache, source model, or privileged correction.
It alternates frozen behavior rollouts, finite student fitting, and EMA refresh.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict

import dill
import hydra
import torch
from omegaconf import open_dict
from torch import nn
from torch.utils.data import DataLoader, Subset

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
from roboverse_learn.il.policies.inversion_osd.pure_diffusion_opsd_policy import (
    PureDiffusionOPSDFlowMatchingUnetImagePolicy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--outer-steps", type=int, default=100)
    parser.add_argument("--inner-steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-6)
    parser.add_argument("--solver-steps", type=int, default=4, help="Student sampler steps")
    parser.add_argument("--teacher-solver-steps", type=int, default=8, help="Frozen teacher sampler steps")
    parser.add_argument("--behavior-ema-decay", type=float, default=0.95)
    parser.add_argument("--opsd-query-points", choices=["midpoint", "both"], default="both")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-eval-batches", type=int, default=20)
    return parser.parse_args()


def _ema_update(target: nn.Module, source: nn.Module, decay: float) -> None:
    """Refresh behavior weights without creating an autograd graph."""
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
            "roboverse_learn.il.policies.inversion_osd.pure_diffusion_opsd_policy."
            "PureDiffusionOPSDFlowMatchingUnetImagePolicy"
        )
        policy_cfg.num_inference_steps = args.solver_steps
        policy_cfg.opsd_query_points = args.opsd_query_points
    policy: PureDiffusionOPSDFlowMatchingUnetImagePolicy = hydra.utils.instantiate(policy_cfg)
    policy.load_state_dict(base_state, strict=True)
    policy.set_normalizer(dataset.get_normalizer())
    policy.to(device)
    policy.requires_grad_(True)
    policy.obs_encoder.requires_grad_(False)
    policy.obs_encoder.eval()
    return policy, policy_cfg


def _make_optimizer(args, policy):
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("pure DiffusionOPSD has no trainable parameters")
    return torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay), parameters


def _next_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _train(
    args: argparse.Namespace,
    policy: PureDiffusionOPSDFlowMatchingUnetImagePolicy,
    behavior: PureDiffusionOPSDFlowMatchingUnetImagePolicy,
    teacher_model: nn.Module,
    dataset,
    device: torch.device,
):
    indexed = Subset(IndexedDataset(dataset), range(len(dataset)))
    loader = DataLoader(indexed, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    iterator = iter(loader)
    optimizer, parameters = _make_optimizer(args, policy)
    policy.train()
    policy.obs_encoder.eval()
    behavior.eval()
    teacher_model.eval()
    history = []

    for outer_step in range(1, args.outer_steps + 1):
        (indices, raw_batch), iterator = _next_batch(iterator, loader)
        del indices
        batch = dataset.postprocess(raw_batch, device)
        with torch.no_grad():
            condition, _ = encode_condition_and_target(policy, batch)
            behavior_rollout = behavior.collect_behavior_rollout(condition)
            before_loss, before_diag = policy.compute_behavior_loss(
                condition,
                teacher_model,
                behavior_rollout,
                args.teacher_solver_steps,
            )

        policy.train()
        for _ in range(args.inner_steps):
            loss, _ = policy.compute_behavior_loss(
                condition,
                teacher_model,
                behavior_rollout,
                args.teacher_solver_steps,
            )
            optimizer.zero_grad()
            loss.backward()
            if args.gradient_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(parameters, args.gradient_clip)
            optimizer.step()

        with torch.no_grad():
            after_loss, after_diag = policy.compute_behavior_loss(
                condition,
                teacher_model,
                behavior_rollout,
                args.teacher_solver_steps,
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
                "teacher_target_rms": float(after_diag["teacher_target_rms"]),
                "query_state_rms": float(after_diag["query_state_rms"]),
                "query_count": float(after_diag["query_count"]),
                "behavior_action_loss_before": float(before_diag["action_loss"]),
            }
        if outer_step == 1 or outer_step % args.log_every == 0 or outer_step == args.outer_steps:
            history.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
    return history


def _build_output_config(args, cfg, policy_cfg):
    output_cfg = copy.deepcopy(cfg)
    with open_dict(output_cfg):
        output_cfg.policy_config = policy_cfg
        output_cfg.policy_name = "pure_diffusion_opsd_fm_unet"
        output_cfg.train_config.training_params.use_ema = False
        output_cfg.train_config.training_params.freeze_encoder = True
        output_cfg.pure_diffusion_opsd_posttrain = {
            "base_checkpoint": str(args.base_checkpoint.resolve()),
            "outer_steps": args.outer_steps,
            "inner_steps": args.inner_steps,
            "behavior_ema_decay": args.behavior_ema_decay,
            "query_points": args.opsd_query_points,
            "target": "high_step_teacher_endpoint_chord_on_behavior_sampler_states",
            "student_solver_steps": args.solver_steps,
            "teacher_solver_steps": args.teacher_solver_steps,
            "inversion_source": False,
            "privileged_correction": False,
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
    if args.solver_steps <= 0 or args.teacher_solver_steps <= 0:
        raise ValueError("solver_steps and teacher_solver_steps must be positive")
    if args.behavior_ema_decay < 0.0 or args.behavior_ema_decay >= 1.0:
        raise ValueError("behavior_ema_decay must be in [0, 1)")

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

    teacher_model = base_policy.model
    teacher_model.requires_grad_(False).eval()
    base_policy.model = nn.Identity()
    base_policy.to("cpu")
    teacher_model.to(device)
    del base_policy
    if device.type == "cuda":
        torch.cuda.empty_cache()

    set_seed(args.seed + 1)
    policy, policy_cfg = _make_policy(args, cfg, base_state, dataset, device)
    behavior = copy.deepcopy(policy).to(device).eval()
    behavior.requires_grad_(False)
    started = time.perf_counter()
    history = _train(args, policy, behavior, teacher_model, dataset, device)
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
        "method": "pure_diffusion_opsd",
        "device": str(device),
        "num_train_samples": len(dataset),
        "baseline_validation": baseline_metrics,
        "posttrain_validation": posttrain_metrics,
        "training_seconds": training_seconds,
        "history": history,
        "config": {
            "outer_steps": args.outer_steps,
            "inner_steps": args.inner_steps,
            "student_solver_steps": args.solver_steps,
            "teacher_solver_steps": args.teacher_solver_steps,
            "behavior_ema_decay": args.behavior_ema_decay,
            "query_points": args.opsd_query_points,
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
