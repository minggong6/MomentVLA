"""Level-1 visual robustness evaluation for raw action-space flow reversal."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import dill
import numpy as np
import torch
import torch.nn.functional as F

from metasim.task.registry import get_task_class
from metasim.utils.demo_util import get_traj
from metasim.utils.setup_util import get_robot
from roboverse_learn.il.policies.a2a.eval_flow_reversal_shift import (
    MujocoLevel1Randomizer,
    build_scenario,
)
from roboverse_learn.il.policies.fm.eval_flow_reversal import midpoint_integrate, sync
from roboverse_learn.il.runners.default_eval_runner import DefaultEvalRunner
from roboverse_learn.il.runners.default_runner import DefaultRunner
from roboverse_learn.il.utils.pytorch_util import dict_apply


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", default="close_box")
    parser.add_argument("--sim", default="mujoco")
    parser.add_argument("--robot", default="franka")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--max-demos", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visual-dir", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials == 0:
        return 0.0, 0.0
    probability = successes / trials
    denominator = 1.0 + z**2 / trials
    center = (probability + z**2 / (2 * trials)) / denominator
    radius = z * math.sqrt(probability * (1 - probability) / trials + z**2 / (4 * trials**2)) / denominator
    return center - radius, center + radius


class RawActionFlowReversalRunner(DefaultEvalRunner):
    """Cache inverted raw-action sources and transport them through level-1 conditions."""

    def __init__(self, *args, num_steps: int, **kwargs):
        self.reversal_steps = num_steps
        self.method = "nominal_reference"
        self.reference_cache = []
        self.generated_references = []
        self.query_index = 0
        self.query_metrics = defaultdict(list)
        super().__init__(*args, **kwargs)

    def configure(self, method: str, reference_cache=None) -> None:
        self.method = method
        self.reference_cache = reference_cache or []
        self.generated_references = []
        self.query_index = 0

    def reset(self):
        super().reset()
        self.query_index = 0

    def _encode_condition(self, obs):
        policy = self.policy
        nobs = policy.normalizer.normalize(obs)
        encoder_input = dict_apply(
            nobs,
            lambda x: x[:, : policy.n_obs_steps].reshape(-1, *x.shape[2:]),
        )
        batch_size = next(iter(nobs.values())).shape[0]
        return policy.obs_encoder(encoder_input).reshape(batch_size, -1)

    def _reference(self):
        if not self.reference_cache:
            raise RuntimeError("Level-1 rollout requires a nominal inversion cache")
        return self.reference_cache[min(self.query_index, len(self.reference_cache) - 1)]

    def _add_action_metrics(self, prefix: str, prediction, target) -> None:
        policy = self.policy
        self.query_metrics[f"{prefix}_normalized_mse"].append(F.mse_loss(prediction, target).item())
        self.query_metrics[f"{prefix}_cosine"].append(
            F.cosine_similarity(prediction.flatten(1), target.flatten(1)).item()
        )
        prediction_raw = policy.normalizer["action"].unnormalize(prediction)
        target_raw = policy.normalizer["action"].unnormalize(target)
        self.query_metrics[f"{prefix}_raw_rmse"].append(
            F.mse_loss(prediction_raw, target_raw).sqrt().item()
        )

    @torch.no_grad()
    def predict_action(self, observaton=None):
        if observaton is not None:
            self.obs.append(observaton)
        obs = self._get_n_steps_obs()
        policy = self.policy
        condition = self._encode_condition(obs)
        device = condition.device

        if self.method == "nominal_reference":
            original_source = torch.randn(
                (condition.shape[0], policy.horizon, policy.action_dim),
                device=device,
                dtype=condition.dtype,
            )
            sync(device)
            start_time = time.perf_counter()
            trajectory = midpoint_integrate(
                policy.model, original_source, condition, self.reversal_steps, reverse=False
            )
            sync(device)
            self.query_metrics["reference_forward_ms"].append((time.perf_counter() - start_time) * 1000.0)

            sync(device)
            start_time = time.perf_counter()
            inverted_source = midpoint_integrate(
                policy.model, trajectory, condition, self.reversal_steps, reverse=True
            )
            sync(device)
            self.query_metrics["inversion_ms"].append((time.perf_counter() - start_time) * 1000.0)

            sync(device)
            start_time = time.perf_counter()
            reconstruction = midpoint_integrate(
                policy.model, inverted_source, condition, self.reversal_steps, reverse=False
            )
            sync(device)
            self.query_metrics["same_condition_forward_ms"].append(
                (time.perf_counter() - start_time) * 1000.0
            )
            self.query_metrics["inverted_vs_original_source_mse"].append(
                F.mse_loss(inverted_source, original_source).item()
            )
            self._add_action_metrics("same_condition_trajectory", reconstruction, trajectory)
            self.generated_references.append(
                {
                    "original_source": original_source.detach().clone(),
                    "inverted_source": inverted_source.detach().clone(),
                    "normalized_trajectory": trajectory.detach().clone(),
                }
            )
        elif self.method in {"inverted_level1", "pure_noise_level1"}:
            reference = self._reference()
            source_key = "inverted_source" if self.method == "inverted_level1" else "original_source"
            metric_prefix = "level1" if self.method == "inverted_level1" else "pure_noise_level1"
            sync(device)
            start_time = time.perf_counter()
            trajectory = midpoint_integrate(
                policy.model,
                reference[source_key],
                condition,
                self.reversal_steps,
                reverse=False,
            )
            sync(device)
            self.query_metrics[f"{metric_prefix}_forward_ms"].append(
                (time.perf_counter() - start_time) * 1000.0
            )
            reference_trajectory = reference["normalized_trajectory"]
            self._add_action_metrics(
                f"{metric_prefix}_vs_reference_trajectory", trajectory, reference_trajectory
            )
            future_start = policy.n_obs_steps - 1
            future_end = future_start + policy.n_action_steps
            self._add_action_metrics(
                f"{metric_prefix}_vs_reference_executed_chunk",
                trajectory[:, future_start:future_end],
                reference_trajectory[:, future_start:future_end],
            )
        else:
            raise ValueError(f"Unknown evaluation mode: {self.method}")

        self.query_index += 1
        future_start = policy.n_obs_steps - 1
        future_end = future_start + policy.n_action_steps
        normalized_actions = trajectory[:, future_start:future_end]
        actions = policy.normalizer["action"].unnormalize(normalized_actions)
        return actions.transpose(0, 1).to(torch.float32)


def rollout(
    env,
    runner,
    initial_state,
    method: str,
    references,
    args: argparse.Namespace,
    demo_index: int,
    randomizer: MujocoLevel1Randomizer,
):
    if method == "nominal_reference":
        randomizer.restore()
    else:
        randomizer.apply(demo_index)
    obs, _ = env.reset(states=[copy.deepcopy(initial_state)])
    runner.configure(method, references)
    runner.reset()

    if args.visual_dir is not None and demo_index == 0:
        import imageio.v3 as iio

        args.visual_dir.mkdir(parents=True, exist_ok=True)
        image = obs.cameras["camera0"].rgb[0].detach().cpu().numpy()
        iio.imwrite(args.visual_dir / f"{method}.png", image)

    success_once = False
    success_step = None
    for step in range(args.max_steps):
        policy_obs = {
            "rgb": obs.cameras["camera0"].rgb,
            "joint_qpos": obs.robots[args.robot].joint_pos,
        }
        actions = runner.get_action(policy_obs)
        obs, _, success, time_out, _ = env.step(actions)
        if bool(success[0]) and not success_once:
            success_once = True
            success_step = step + 1
        if method != "nominal_reference" and success_once:
            break
        if bool(time_out[0]):
            break

    return {
        "success": success_once,
        "success_step": success_step,
        "steps": step + 1,
        "num_policy_queries": runner.query_index,
    }


def summarize(metrics) -> dict[str, float]:
    return {key: float(np.mean(values)) for key, values in sorted(metrics.items()) if values}


def evaluate(args: argparse.Namespace) -> dict:
    if args.sim != "mujoco":
        raise ValueError("The level-1 raw-action evaluator currently supports MuJoCo")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    payload = torch.load(args.checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    default_runner = DefaultRunner(cfg, output_dir=str(args.checkpoint.parent.parent))
    task_cls = get_task_class(args.task)
    scenario = build_scenario(task_cls, args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    env = task_cls(scenario, device=device)
    initial_states, _, _ = get_traj(env.traj_filepath, get_robot(args.robot), env.handler)
    policy_runner = RawActionFlowReversalRunner(
        default_runner,
        scenario=scenario,
        num_envs=1,
        checkpoint_path=args.checkpoint,
        device=str(device),
        task_name=args.task,
        subset="fm_flow_reversal_level1",
        num_steps=args.num_steps,
    )
    randomizer = MujocoLevel1Randomizer(env.handler, args.seed)
    methods = ["nominal_reference", "inverted_level1", "pure_noise_level1"]
    successes = {method: 0 for method in methods}
    episodes = []

    try:
        for demo_index, initial_state in enumerate(initial_states[: args.max_demos]):
            nominal = rollout(
                env, policy_runner, initial_state, methods[0], None, args, demo_index, randomizer
            )
            references = list(policy_runner.generated_references)
            level1 = rollout(
                env, policy_runner, initial_state, methods[1], references, args, demo_index, randomizer
            )
            pure_noise_level1 = rollout(
                env, policy_runner, initial_state, methods[2], references, args, demo_index, randomizer
            )
            records = {methods[0]: nominal, methods[1]: level1, methods[2]: pure_noise_level1}
            for method in methods:
                successes[method] += int(records[method]["success"])
            episodes.append({"demo_index": demo_index, "methods": records})
            print(
                f"demo={demo_index} success={{{methods[0]!r}: {nominal['success']}, "
                f"{methods[1]!r}: {level1['success']}, "
                f"{methods[2]!r}: {pure_noise_level1['success']}}}",
                flush=True,
            )
    finally:
        randomizer.restore()
        env.close()

    completed = len(episodes)
    method_results = {}
    for method in methods:
        low, high = wilson_interval(successes[method], completed)
        method_results[method] = {
            "successes": successes[method],
            "trials": completed,
            "success_rate": successes[method] / completed if completed else 0.0,
            "wilson_95_low": low,
            "wilson_95_high": high,
        }
    nominal_successes = [episode for episode in episodes if episode["methods"][methods[0]]["success"]]
    conditional_results = {}
    for method in methods[1:]:
        conditional_successes = sum(
            episode["methods"][method]["success"] for episode in nominal_successes
        )
        conditional_results[method] = {
            "successes": conditional_successes,
            "trials": len(nominal_successes),
            "success_rate": conditional_successes / len(nominal_successes) if nominal_successes else 0.0,
        }
    return {
        "checkpoint": str(args.checkpoint),
        "policy_class": type(policy_runner.policy).__name__,
        "action_autoencoder": False,
        "flow_space": "normalized raw action trajectory",
        "action_shape": [policy_runner.policy.horizon, policy_runner.policy.action_dim],
        "task": args.task,
        "sim": args.sim,
        "condition_perturbation": "level1_mujoco_material_texture",
        "num_flow_steps": args.num_steps,
        "solver": "explicit_midpoint",
        "model_evaluations_per_direction": 2 * args.num_steps,
        "method_results": method_results,
        "level1_given_nominal_success": conditional_results,
        "query_metrics": summarize(policy_runner.query_metrics),
        "episodes": episodes,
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
