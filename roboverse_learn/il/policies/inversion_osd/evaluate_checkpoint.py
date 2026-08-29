"""Evaluate a converted checkpoint using the exact configuration stored in it."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import dill
import numpy as np
import torch
from omegaconf import open_dict

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task")
    parser.add_argument("--sim", choices=["mujoco", "isaacsim", "isaaclab", "isaacgym"])
    parser.add_argument("--level", type=int, choices=[0, 1, 2, 3])
    parser.add_argument("--scene-mode", type=int, choices=[0, 1, 2, 3])
    parser.add_argument("--max-demo", type=int)
    parser.add_argument("--max-step", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--gpu-id", type=int)
    parser.add_argument("--randomization-seed", type=int)
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--obs-type", choices=["joint_pos", "ee"])
    parser.add_argument("--action-type", choices=["joint_pos", "ee"])
    parser.add_argument("--source-temperature", type=float)
    parser.add_argument("--deterministic-source", action="store_true")
    parser.add_argument("--inference-source", choices=["gaussian", "learned"])
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    random.seed(args.policy_seed)
    np.random.seed(args.policy_seed)
    torch.manual_seed(args.policy_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.policy_seed)
    from roboverse_learn.il.runners.default_runner import DefaultRunner

    payload = torch.load(
        args.checkpoint.open("rb"),
        pickle_module=dill,
        map_location="cpu",
    )
    cfg = copy.deepcopy(payload["cfg"])
    updates = {
        "task": args.task,
        "sim": args.sim,
        "level": args.level,
        "scene_mode": args.scene_mode,
        "max_demo": args.max_demo,
        "max_step": args.max_step,
        "num_envs": args.num_envs,
        "gpu_id": args.gpu_id,
        "randomization_seed": args.randomization_seed,
        "policy_seed": args.policy_seed,
    }
    with open_dict(cfg):
        for key, value in updates.items():
            if value is not None:
                cfg.eval_config.eval_args[key] = value
        if args.obs_type is not None:
            cfg.eval_config.policy_runner.obs.obs_type = args.obs_type
        if args.action_type is not None:
            cfg.eval_config.policy_runner.action.action_type = args.action_type
        if args.source_temperature is not None:
            cfg.policy_config.source_temperature = args.source_temperature
        if args.deterministic_source:
            cfg.policy_config.deterministic_source = True
        if args.inference_source is not None:
            cfg.policy_config.inference_source = args.inference_source
        cfg.train_enable = False
        cfg.eval_enable = True
        cfg.eval_path = str(args.checkpoint.resolve())
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = args.checkpoint.parent.parent
    runner = DefaultRunner(cfg, output_dir=str(output_dir))
    # Model construction consumes RNG differently across architectures. Reset
    # after construction so the first policy sample is checkpoint-independent.
    random.seed(args.policy_seed)
    np.random.seed(args.policy_seed)
    torch.manual_seed(args.policy_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.policy_seed)
    runner.evaluate(ckpt_path=args.checkpoint)


if __name__ == "__main__":
    main()
