"""Post-train adaptive-source FM policies on their deployed sampler states."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict

import hydra
import torch
from omegaconf import open_dict
from torch.utils.data import DataLoader

from roboverse_learn.il.policies.inversion_osd.adaptive_policy import (
    AdaptiveSourceOnSamplerFlowMatchingUnetImagePolicy,
)
from roboverse_learn.il.policies.inversion_osd.posttrain import (
    cpu_state_dict,
    evaluate_action_fit,
    load_base,
    resolve_device,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--method", choices=["source_only", "on_sampler_only", "joint"], required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--flow-learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--source-learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-6)
    parser.add_argument("--solver-steps", type=int, default=4)
    parser.add_argument("--source-hidden-dim", type=int, default=512)
    parser.add_argument("--residual-scale", type=float, default=0.5)
    parser.add_argument("--source-temperature", type=float, default=1.0)
    parser.add_argument("--candidate-count", type=int, default=2)
    parser.add_argument("--softmin-temperature", type=float, default=0.05)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-eval-batches", type=int, default=20)
    return parser.parse_args()


def make_policy(args, cfg, base_state, dataset, device):
    policy_cfg = copy.deepcopy(cfg.policy_config)
    with open_dict(policy_cfg):
        policy_cfg._target_ = (
            "roboverse_learn.il.policies.inversion_osd.adaptive_policy."
            "AdaptiveSourceOnSamplerFlowMatchingUnetImagePolicy"
        )
        policy_cfg.num_inference_steps = args.solver_steps
        policy_cfg.source_hidden_dim = args.source_hidden_dim
        policy_cfg.residual_scale = args.residual_scale
        policy_cfg.source_temperature = args.source_temperature
        policy_cfg.posttrain_stage = args.method
        policy_cfg.inference_source = "learned"
        policy_cfg.candidate_count = args.candidate_count
        policy_cfg.softmin_temperature = args.softmin_temperature
    policy: AdaptiveSourceOnSamplerFlowMatchingUnetImagePolicy = hydra.utils.instantiate(policy_cfg)
    transfer = policy.load_base_state_dict(base_state)
    policy.set_normalizer(dataset.get_normalizer())
    policy.to(device)
    policy.configure_trainable_parameters(freeze_encoder=True)
    return policy, policy_cfg, transfer


def make_optimizer(args, policy):
    groups = []
    flow_parameters = [parameter for parameter in policy.model.parameters() if parameter.requires_grad]
    source_parameters = [parameter for parameter in policy.source_model.parameters() if parameter.requires_grad]
    if flow_parameters:
        groups.append({"params": flow_parameters, "lr": args.flow_learning_rate})
    if source_parameters:
        groups.append({"params": source_parameters, "lr": args.source_learning_rate})
    if not groups:
        raise ValueError("post-training has no trainable parameters")
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def train(args, policy, dataset, device) -> list:
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    optimizer = make_optimizer(args, policy)
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    policy.train()
    policy.obs_encoder.eval()
    iterator = iter(loader)
    history = []
    for step in range(1, args.steps + 1):
        try:
            raw_batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            raw_batch = next(iterator)
        batch = dataset.postprocess(raw_batch, device)
        loss = policy.compute_loss(batch)
        optimizer.zero_grad()
        loss.backward()
        if args.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(parameters, args.gradient_clip)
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
        output_cfg.policy_name = "adaptive_source_on_sampler_fm_unet"
        output_cfg.train_config.training_params.use_ema = False
        output_cfg.train_config.training_params.freeze_encoder = True
        output_cfg.adaptive_source_posttrain = {
            "base_checkpoint": str(args.base_checkpoint.resolve()),
            "method": args.method,
            "steps": args.steps,
            "solver_steps": args.solver_steps,
            "candidate_count": args.candidate_count,
            "loss": "softmin_huber_endpoint_through_deployed_midpoint_sampler",
        }
    return output_cfg


def save_checkpoint(args, cfg, policy) -> None:
    import dill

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
    set_seed(args.seed)
    device = resolve_device(args.device)
    _, cfg, base_policy, base_state, dataset = load_base(args, device)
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
    base_policy.to("cpu")
    del base_policy
    if device.type == "cuda":
        torch.cuda.empty_cache()

    set_seed(args.seed + 1)
    policy, policy_cfg, transfer = make_policy(args, cfg, base_state, dataset, device)
    started = time.perf_counter()
    history = train(args, policy, dataset, device)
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
        "num_train_samples": len(dataset),
        "baseline_validation": baseline_metrics,
        "posttrain_validation": posttrain_metrics,
        "training_seconds": training_seconds,
        "base_transfer": transfer,
        "history": history,
    }
    args.output_checkpoint.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    result = run(parse_args())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
