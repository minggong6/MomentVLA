"""Paired MetaSim rollout evaluation for cached A2A flow-reversal latents."""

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

from metasim.scenario.cameras import PinholeCameraCfg
from metasim.scenario.lights import DiskLightCfg, SphereLightCfg
from metasim.task.registry import get_task_class
from metasim.utils.demo_util import get_traj
from metasim.utils.setup_util import get_robot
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
    parser.add_argument("--num-steps", type=int, default=6)
    parser.add_argument("--max-demos", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--offset-x", type=float, default=0.02)
    parser.add_argument("--offset-y", type=float, default=0.0)
    parser.add_argument("--object-name", default="box_base")
    parser.add_argument("--condition-perturbation", choices=["position", "level1"], default="position")
    parser.add_argument("--visual-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials == 0:
        return 0.0, 0.0
    probability = successes / trials
    denominator = 1.0 + z**2 / trials
    center = (probability + z**2 / (2 * trials)) / denominator
    radius = z * math.sqrt(probability * (1 - probability) / trials + z**2 / (4 * trials**2)) / denominator
    return center - radius, center + radius


def build_scenario(task_cls, args: argparse.Namespace):
    camera = PinholeCameraCfg(
        name="camera0",
        data_types=["rgb", "depth"],
        width=256,
        height=256,
        pos=(1.5, 0.0, 1.5),
        look_at=(0.0, 0.0, 0.0),
    )
    lights = [
        DiskLightCfg(
            name="ceiling_main",
            intensity=12000.0,
            color=(1.0, 1.0, 1.0),
            radius=1.2,
            pos=(0.0, 0.0, 2.8),
            rot=(0.7071, 0.0, 0.0, 0.7071),
        ),
        SphereLightCfg(
            name="ceiling_ne",
            intensity=5000.0,
            color=(1.0, 1.0, 1.0),
            radius=0.6,
            pos=(1.0, 1.0, 2.5),
        ),
        SphereLightCfg(
            name="ceiling_nw",
            intensity=5000.0,
            color=(1.0, 1.0, 1.0),
            radius=0.6,
            pos=(-1.0, 1.0, 2.5),
        ),
        SphereLightCfg(
            name="ceiling_sw",
            intensity=5000.0,
            color=(1.0, 1.0, 1.0),
            radius=0.6,
            pos=(-1.0, -1.0, 2.5),
        ),
        SphereLightCfg(
            name="ceiling_se",
            intensity=5000.0,
            color=(1.0, 1.0, 1.0),
            radius=0.6,
            pos=(1.0, -1.0, 2.5),
        ),
    ]
    return task_cls.scenario.update(
        robots=[args.robot],
        simulator=args.sim,
        num_envs=1,
        headless=True,
        lights=lights,
        cameras=[camera],
    )


class MujocoLevel1Randomizer:
    """MuJoCo equivalent of level-1 visual material/texture randomization.

    The repository's generic level-1 randomizer operates on IsaacSim USD/MDL
    assets. This implementation perturbs only MuJoCo rendering properties and
    leaves poses, collision geometry, friction, and dynamics unchanged.
    """

    def __init__(self, handler, seed: int):
        self.handler = handler
        self.model = handler.physics.model
        self.seed = seed
        self.texture_data_name = "tex_data" if hasattr(self.model, "tex_data") else "tex_rgb"
        self.original_texture_data = getattr(self.model, self.texture_data_name).copy()
        self.original_mat_rgba = self.model.mat_rgba.copy()
        self.original_mat_specular = self.model.mat_specular.copy()
        self.original_mat_shininess = self.model.mat_shininess.copy()
        self.original_mat_reflectance = self.model.mat_reflectance.copy()
        self.texture_ids = [
            index
            for index in range(self.model.ntex)
            if self.model.id2name(index, "texture") in {"texplane", "box_base/texplane"}
        ]
        self.material_ids = [
            index
            for index in range(self.model.nmat)
            if self.model.id2name(index, "material")
            in {"matplane", "box_base/matplane", "box_base/visualgeom"}
        ]

    def restore(self) -> None:
        getattr(self.model, self.texture_data_name)[:] = self.original_texture_data
        self.model.mat_rgba[:] = self.original_mat_rgba
        self.model.mat_specular[:] = self.original_mat_specular
        self.model.mat_shininess[:] = self.original_mat_shininess
        self.model.mat_reflectance[:] = self.original_mat_reflectance

    def apply(self, demo_index: int) -> None:
        self.restore()
        rng = np.random.default_rng(self.seed + 1009 * demo_index)
        for texture_id in self.texture_ids:
            width = int(self.model.tex_width[texture_id])
            height = int(self.model.tex_height[texture_id])
            address = int(self.model.tex_adr[texture_id])
            color_a = rng.integers(35, 221, size=3, dtype=np.uint8)
            color_b = rng.integers(35, 221, size=3, dtype=np.uint8)
            # Enforce visible contrast so this is a meaningful condition shift.
            while np.abs(color_a.astype(int) - color_b.astype(int)).mean() < 55:
                color_b = rng.integers(35, 221, size=3, dtype=np.uint8)
            tile = max(4, min(width, height) // 8)
            yy, xx = np.indices((height, width))
            checker = ((xx // tile + yy // tile) % 2).astype(bool)
            pixels = np.where(checker[..., None], color_a, color_b)
            size = width * height * 3
            getattr(self.model, self.texture_data_name)[address : address + size] = pixels.reshape(-1)

        for material_id in self.material_ids:
            self.model.mat_rgba[material_id, :3] = rng.uniform(0.65, 1.0, size=3)
            self.model.mat_specular[material_id] = rng.uniform(0.0, 0.8)
            self.model.mat_shininess[material_id] = rng.uniform(0.05, 0.9)
            self.model.mat_reflectance[material_id] = rng.uniform(0.0, 0.35)

        self.handler.physics.forward()


class CachedFlowReversalRunner(DefaultEvalRunner):
    """Invert nominal action chunks, then reuse their latents under a shifted condition."""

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

    def _encode_observation(self, obs):
        policy = self.policy
        nobs = policy.normalizer.normalize(obs)
        encoder_input = dict_apply(
            nobs,
            lambda x: x[:, : policy.n_obs_steps].reshape(-1, *x.shape[2:]),
        )
        obs_features = policy.obs_encoder(encoder_input).reshape(1, -1)
        condition = policy.obs_projector(obs_features)
        history = nobs["agent_pos"][:, : policy.n_obs_steps]
        return condition, policy._encode_history_source(history)

    def _reference(self):
        if not self.reference_cache:
            raise RuntimeError(f"Method {self.method} requires a nominal reference cache")
        return self.reference_cache[min(self.query_index, len(self.reference_cache) - 1)]

    @torch.no_grad()
    def predict_action(self, observaton=None):
        if observaton is not None:
            self.obs.append(observaton)
        obs = self._get_n_steps_obs()
        policy = self.policy
        condition, history_latent = self._encode_observation(obs)
        device = condition.device

        if self.method == "nominal_reference":
            sync(device)
            start_time = time.perf_counter()
            output_latent = policy.flow_matcher.sample(
                policy.flow_net,
                shape=history_latent.shape,
                device=device,
                start=history_latent,
                num_steps=self.reversal_steps,
                global_cond=condition,
            )
            sync(device)
            self.query_metrics["reference_forward_ms"].append((time.perf_counter() - start_time) * 1000.0)
            normalized_chunk = policy.action_decoder(output_latent)
            reference_latent = policy.action_encoder(normalized_chunk)

            sync(device)
            start_time = time.perf_counter()
            inverted_latent = policy.flow_matcher.reverse_sample(
                policy.flow_net,
                start=reference_latent,
                num_steps=self.reversal_steps,
                global_cond=condition,
            )
            sync(device)
            self.query_metrics["inversion_ms"].append((time.perf_counter() - start_time) * 1000.0)

            sync(device)
            start_time = time.perf_counter()
            reconstructed_latent = policy.flow_matcher.sample(
                policy.flow_net,
                shape=inverted_latent.shape,
                device=device,
                start=inverted_latent,
                num_steps=self.reversal_steps,
                global_cond=condition,
            )
            sync(device)
            self.query_metrics["same_condition_forward_ms"].append(
                (time.perf_counter() - start_time) * 1000.0
            )
            reconstructed_chunk = policy.action_decoder(reconstructed_latent)
            self.generated_references.append(
                {
                    "inverted_latent": inverted_latent.detach().clone(),
                    "normalized_chunk": normalized_chunk.detach().clone(),
                }
            )
            self.query_metrics["inverted_vs_nominal_history_mse"].append(
                F.mse_loss(inverted_latent, history_latent).item()
            )
            self.query_metrics["same_condition_latent_mse"].append(
                F.mse_loss(reconstructed_latent, reference_latent).item()
            )
            self.query_metrics["same_condition_chunk_normalized_mse"].append(
                F.mse_loss(reconstructed_chunk, normalized_chunk).item()
            )
            self.query_metrics["same_condition_chunk_cosine"].append(
                F.cosine_similarity(reconstructed_chunk.flatten(1), normalized_chunk.flatten(1)).item()
            )
            reconstructed_raw = policy.normalizer["action"].unnormalize(reconstructed_chunk)
            reference_raw = policy.normalizer["action"].unnormalize(normalized_chunk)
            self.query_metrics["same_condition_chunk_raw_rmse"].append(
                F.mse_loss(reconstructed_raw, reference_raw).sqrt().item()
            )
        elif self.method.startswith("inverted_"):
            reference = self._reference()
            source = reference["inverted_latent"]
            sync(device)
            start_time = time.perf_counter()
            output_latent = policy.flow_matcher.sample(
                policy.flow_net,
                shape=source.shape,
                device=device,
                start=source,
                num_steps=self.reversal_steps,
                global_cond=condition,
            )
            sync(device)
            self.query_metrics["changed_condition_forward_ms"].append(
                (time.perf_counter() - start_time) * 1000.0
            )
            normalized_chunk = policy.action_decoder(output_latent)
            reference_chunk = reference["normalized_chunk"]
            self.query_metrics["changed_condition_vs_reference_normalized_mse"].append(
                F.mse_loss(normalized_chunk, reference_chunk).item()
            )
            self.query_metrics["changed_condition_vs_reference_cosine"].append(
                F.cosine_similarity(normalized_chunk.flatten(1), reference_chunk.flatten(1)).item()
            )
            changed_raw = policy.normalizer["action"].unnormalize(normalized_chunk)
            reference_raw = policy.normalizer["action"].unnormalize(reference_chunk)
            self.query_metrics["changed_condition_vs_reference_raw_rmse"].append(
                F.mse_loss(changed_raw, reference_raw).sqrt().item()
            )
        else:
            raise ValueError(f"Unknown evaluation mode: {self.method}")

        self.query_index += 1
        action_chunk = policy.normalizer["action"].unnormalize(normalized_chunk)
        return action_chunk.transpose(0, 1).to(torch.float32)


def make_initial_state(initial_state, method: str, args: argparse.Namespace):
    state = copy.deepcopy(initial_state)
    if method == "inverted_shifted" and args.condition_perturbation == "position":
        state["objects"][args.object_name]["pos"][0] += args.offset_x
        state["objects"][args.object_name]["pos"][1] += args.offset_y
    return state


def rollout_method(
    env,
    policy_runner,
    initial_state,
    method: str,
    references,
    args: argparse.Namespace,
    demo_index: int,
    visual_randomizer: MujocoLevel1Randomizer | None,
):
    if visual_randomizer is not None:
        if method == "nominal_reference":
            visual_randomizer.restore()
        else:
            visual_randomizer.apply(demo_index)
    state = make_initial_state(initial_state, method, args)
    obs, _ = env.reset(states=[state])
    if args.visual_dir is not None and demo_index == 0:
        import imageio.v3 as iio

        args.visual_dir.mkdir(parents=True, exist_ok=True)
        image = obs.cameras["camera0"].rgb[0].detach().cpu().numpy()
        iio.imwrite(args.visual_dir / f"{method}.png", image)
    policy_runner.configure(method, references)
    policy_runner.reset()
    success_once = False
    success_step = None

    for step in range(args.max_steps):
        policy_obs = {
            "rgb": obs.cameras["camera0"].rgb,
            "joint_qpos": obs.robots[args.robot].joint_pos,
        }
        actions = policy_runner.get_action(policy_obs)
        obs, _, success, time_out, _ = env.step(actions)
        if bool(success[0]) and not success_once:
            success_once = True
            success_step = step + 1

        # Continue the nominal rollout after success so the shifted rollout has
        # a reference latent for every possible policy query.
        if method != "nominal_reference" and success_once:
            break
        if bool(time_out[0]):
            break

    return {
        "success": success_once,
        "success_step": success_step,
        "steps": step + 1,
        "num_policy_queries": policy_runner.query_index,
    }


def summarize_query_metrics(query_metrics) -> dict[str, float]:
    return {key: float(np.mean(values)) for key, values in sorted(query_metrics.items()) if values}


def evaluate(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    payload = torch.load(args.checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    default_runner = DefaultRunner(cfg, output_dir=str(args.checkpoint.parent.parent))
    task_cls = get_task_class(args.task)
    scenario = build_scenario(task_cls, args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    env = task_cls(scenario, device=device)
    robot = get_robot(args.robot)
    initial_states, _, _ = get_traj(env.traj_filepath, robot, env.handler)
    policy_runner = CachedFlowReversalRunner(
        default_runner,
        scenario=scenario,
        num_envs=1,
        checkpoint_path=args.checkpoint,
        device=str(device),
        task_name=args.task,
        subset="flow_reversal_shift",
        num_steps=args.num_steps,
    )

    if args.condition_perturbation == "level1" and args.sim != "mujoco":
        raise ValueError("This inversion evaluator currently implements level1 for the MuJoCo backend")
    visual_randomizer = (
        MujocoLevel1Randomizer(env.handler, args.seed) if args.condition_perturbation == "level1" else None
    )
    perturbed_method = "inverted_level1" if args.condition_perturbation == "level1" else "inverted_shifted"
    methods = ["nominal_reference", perturbed_method]
    successes = {method: 0 for method in methods}
    episode_records = []
    try:
        for demo_index, initial_state in enumerate(initial_states[: args.max_demos]):
            method_records = {}
            nominal_record = rollout_method(
                env, policy_runner, initial_state, "nominal_reference", None, args, demo_index, visual_randomizer
            )
            references = list(policy_runner.generated_references)
            method_records["nominal_reference"] = nominal_record
            successes["nominal_reference"] += int(nominal_record["success"])

            shifted_record = rollout_method(
                env, policy_runner, initial_state, perturbed_method, references, args, demo_index, visual_randomizer
            )
            method_records[perturbed_method] = shifted_record
            successes[perturbed_method] += int(shifted_record["success"])

            episode_records.append({"demo_index": demo_index, "methods": method_records})
            summary = {method: record["success"] for method, record in method_records.items()}
            print(f"demo={demo_index} success={summary}", flush=True)
    finally:
        env.close()

    completed = len(episode_records)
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

    nominal_successes = [
        episode for episode in episode_records if episode["methods"]["nominal_reference"]["success"]
    ]
    conditional_successes = sum(episode["methods"][perturbed_method]["success"] for episode in nominal_successes)

    return {
        "checkpoint": str(args.checkpoint),
        "task": args.task,
        "sim": args.sim,
        "condition_perturbation": args.condition_perturbation,
        "offset": {"x": args.offset_x, "y": args.offset_y},
        "num_flow_steps": args.num_steps,
        "methods": methods,
        "conceptual_nfe_per_query": {
            "one_time_reference_inversion": args.num_steps,
            "same_condition_reconstruction_forward": args.num_steps,
            "changed_condition_cached_forward": args.num_steps,
        },
        "method_results": method_results,
        "inverted_perturbed_given_nominal_success": {
            "successes": conditional_successes,
            "trials": len(nominal_successes),
            "success_rate": conditional_successes / len(nominal_successes) if nominal_successes else 0.0,
        },
        "query_metrics": summarize_query_metrics(policy_runner.query_metrics),
        "episodes": episode_records,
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
