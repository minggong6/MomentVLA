"""CPU toy experiment for inversion-conditioned sources and on-sampler distillation.

The experiment intentionally uses only PyTorch so it can run without RoboVerse,
simulators, Diffusers, or robot checkpoints.  It tests the first three feasibility
questions for the proposal:

1. Can the deployed finite-step flow solver reconstruct expert actions after inversion?
2. Are inverse seeds predictable from observations beyond a standard-normal baseline?
3. Does frozen-teacher supervision on student-visited states beat matched extra FM training?
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from roboverse_learn.il.policies.inversion_osd.flow_solver import euler_rollout, invert_euler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-size", type=int, default=1536)
    parser.add_argument("--test-size", type=int, default=512)
    parser.add_argument("--base-steps", type=int, default=700)
    parser.add_argument("--source-steps", type=int, default=500)
    parser.add_argument("--post-steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--solver-steps", type=int, default=6)
    parser.add_argument("--fixed-point-iterations", type=int, default=64)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Execution device. 'auto' uses CUDA when available.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("il_outputs/inversion_osd_toy"))
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested_device)


def expert_action(condition: torch.Tensor) -> torch.Tensor:
    """Smooth nonlinear action chunk flattened to four dimensions."""
    x = condition[:, 0]
    y = condition[:, 1]
    return torch.stack(
        [
            torch.sin(math.pi * x) + 0.20 * y,
            torch.cos(math.pi * y) - 0.30 * x,
            x * y + 0.35 * torch.sin(math.pi * (x + y)),
            0.55 * (x.square() - y.square()) + 0.20 * x,
        ],
        dim=-1,
    )


def make_dataset(size: int, *, seed: int, span: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    condition = (2.0 * torch.rand(size, 2, generator=generator) - 1.0) * span
    action = expert_action(condition)
    return condition, action


class VelocityMLP(nn.Module):
    def __init__(self, action_dim: int = 4, condition_dim: int = 2, hidden_dim: int = 96) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(action_dim + condition_dim + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        time_features = torch.stack(
            [timestep, torch.sin(math.pi * timestep), torch.cos(math.pi * timestep)],
            dim=-1,
        )
        return self.network(torch.cat([sample, condition, time_features], dim=-1))


class ConditionalGaussianSource(nn.Module):
    def __init__(self, condition_dim: int = 2, action_dim: int = 4, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * action_dim),
        )
        self.action_dim = action_dim

    def distribution_parameters(self, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, raw_log_std = self.network(condition).split(self.action_dim, dim=-1)
        log_std = torch.clamp(raw_log_std, min=-3.5, max=1.5)
        return mean, log_std

    def sample(self, condition: torch.Tensor) -> torch.Tensor:
        mean, log_std = self.distribution_parameters(condition)
        return mean + log_std.exp() * torch.randn_like(mean)

    def nll(self, condition: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mean, log_std = self.distribution_parameters(condition)
        standardized = (target - mean) * torch.exp(-log_std)
        return (0.5 * standardized.square() + log_std + 0.5 * math.log(2.0 * math.pi)).mean()

    def kl_to_standard_normal(self, condition: torch.Tensor) -> torch.Tensor:
        mean, log_std = self.distribution_parameters(condition)
        variance = torch.exp(2.0 * log_std)
        return 0.5 * (mean.square() + variance - 1.0 - 2.0 * log_std).mean()


def sample_batch(
    condition: torch.Tensor,
    action: torch.Tensor,
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    indices = torch.randint(condition.shape[0], (batch_size,), device=condition.device)
    return condition[indices], action[indices], indices


def flow_matching_loss(model: VelocityMLP, condition: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    source = torch.randn_like(action)
    time_value = torch.rand(action.shape[0], device=action.device, dtype=action.dtype)
    time_expanded = time_value[:, None]
    state = (1.0 - time_expanded) * source + time_expanded * action
    target_velocity = action - source
    return F.mse_loss(model(state, time_value, condition), target_velocity)


def train_base(
    model: VelocityMLP,
    condition: torch.Tensor,
    action: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
) -> List[float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.0e-5)
    losses = []
    model.train()
    for step in range(steps):
        batch_condition, batch_action, _ = sample_batch(condition, action, batch_size)
        loss = flow_matching_loss(model, batch_condition, batch_action)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            losses.append(float(loss.detach()))
    return losses


@torch.no_grad()
def invert_dataset(
    model: VelocityMLP,
    condition: torch.Tensor,
    action: torch.Tensor,
    *,
    solver_steps: int,
    fixed_point_iterations: int,
    batch_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    model.eval()
    all_sources = []
    all_trajectories = []
    squared_error = []
    max_error = []
    for start in range(0, condition.shape[0], batch_size):
        batch_condition = condition[start : start + batch_size]
        batch_action = action[start : start + batch_size]
        source, trajectory = invert_euler(
            model,
            batch_action,
            batch_condition,
            solver_steps,
            fixed_point_iterations=fixed_point_iterations,
            return_trajectory=True,
        )
        reconstruction = euler_rollout(model, source, batch_condition, solver_steps)
        error = reconstruction - batch_action
        all_sources.append(source)
        all_trajectories.append(torch.stack(trajectory, dim=1))
        squared_error.append(error.square())
        max_error.append(error.abs())
    sources = torch.cat(all_sources)
    trajectories = torch.cat(all_trajectories)
    squared_error_tensor = torch.cat(squared_error)
    max_error_tensor = torch.cat(max_error)
    metrics = {
        "cycle_mse": float(squared_error_tensor.mean()),
        "cycle_rmse": float(squared_error_tensor.mean().sqrt()),
        "cycle_max_abs": float(max_error_tensor.max()),
        "source_mean": float(sources.mean()),
        "source_std": float(sources.std()),
        "source_rms": float(sources.square().mean().sqrt()),
    }
    return sources, trajectories, metrics


def train_source(
    source_model: ConditionalGaussianSource,
    condition: torch.Tensor,
    inverse_source: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
) -> List[float]:
    optimizer = torch.optim.AdamW(source_model.parameters(), lr=2.0e-3, weight_decay=1.0e-5)
    losses = []
    source_model.train()
    for step in range(steps):
        indices = torch.randint(condition.shape[0], (batch_size,), device=condition.device)
        batch_condition = condition[indices]
        batch_source = inverse_source[indices]
        loss = source_model.nll(batch_condition, batch_source)
        loss = loss + 0.01 * source_model.kl_to_standard_normal(batch_condition)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            losses.append(float(loss.detach()))
    return losses


def train_matched_sft(
    model: VelocityMLP,
    condition: torch.Tensor,
    action: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
) -> List[float]:
    return train_base(model, condition, action, steps=steps, batch_size=batch_size)


def train_joint_osd(
    student: VelocityMLP,
    teacher: VelocityMLP,
    source_model: ConditionalGaussianSource,
    condition: torch.Tensor,
    action: torch.Tensor,
    inverse_source: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
    solver_steps: int,
) -> List[Dict[str, float]]:
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(source_model.parameters()),
        lr=8.0e-4,
        weight_decay=1.0e-5,
    )
    history = []
    student.train()
    teacher.eval()
    teacher.requires_grad_(False)
    source_model.train()
    dt = 1.0 / solver_steps

    for step in range(steps):
        batch_condition, batch_action, indices = sample_batch(condition, action, batch_size)
        batch_inverse_source = inverse_source[indices]
        sampled_source = source_model.sample(batch_condition)
        endpoint, trajectory = euler_rollout(
            student,
            sampled_source,
            batch_condition,
            solver_steps,
            return_trajectory=True,
        )

        osd_losses = []
        for solver_index, state in enumerate(trajectory[:-1]):
            time_value = torch.full(
                (batch_size,),
                solver_index * dt,
                device=state.device,
                dtype=state.dtype,
            )
            query_state = state.detach()
            student_velocity = student(query_state, time_value, batch_condition)
            with torch.no_grad():
                teacher_velocity = teacher(query_state, time_value, batch_condition)
            osd_losses.append(F.mse_loss(student_velocity, teacher_velocity))

        osd_loss = torch.stack(osd_losses).mean()
        endpoint_loss = F.mse_loss(endpoint, batch_action)
        preserve_loss = flow_matching_loss(student, batch_condition, batch_action)
        source_nll = source_model.nll(batch_condition, batch_inverse_source)
        source_kl = source_model.kl_to_standard_normal(batch_condition)
        loss = osd_loss + 0.75 * endpoint_loss + 0.15 * preserve_loss + 0.10 * source_nll + 0.002 * source_kl

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(source_model.parameters()), 5.0)
        optimizer.step()

        if step % 50 == 0 or step == steps - 1:
            history.append(
                {
                    "total": float(loss.detach()),
                    "osd": float(osd_loss.detach()),
                    "endpoint": float(endpoint_loss.detach()),
                    "preserve": float(preserve_loss.detach()),
                    "source_nll": float(source_nll.detach()),
                },
            )
    return history


@torch.no_grad()
def source_learnability_metrics(
    source_model: ConditionalGaussianSource,
    condition: torch.Tensor,
    inverse_source: torch.Tensor,
) -> Dict[str, float]:
    source_model.eval()
    mean, log_std = source_model.distribution_parameters(condition)
    learned_nll = source_model.nll(condition, inverse_source)
    standard_normal_nll = (0.5 * inverse_source.square() + 0.5 * math.log(2.0 * math.pi)).mean()
    zero_mse = inverse_source.square().mean()
    mean_mse = F.mse_loss(mean, inverse_source)
    r2 = 1.0 - mean_mse / zero_mse.clamp_min(1.0e-8)
    return {
        "standard_normal_nll": float(standard_normal_nll),
        "conditional_source_nll": float(learned_nll),
        "nll_improvement": float(standard_normal_nll - learned_nll),
        "inverse_seed_mean_prediction_mse": float(mean_mse),
        "inverse_seed_zero_prediction_mse": float(zero_mse),
        "inverse_seed_mean_r2_vs_zero": float(r2),
        "predicted_std_mean": float(log_std.exp().mean()),
    }


@torch.no_grad()
def evaluate_policy(
    model: VelocityMLP,
    condition: torch.Tensor,
    target_action: torch.Tensor,
    *,
    solver_steps: int,
    source_model: Optional[ConditionalGaussianSource] = None,
    samples_per_condition: int = 4,
    source_noise_std: float = 0.0,
) -> Dict[str, float]:
    model.eval()
    if source_model is not None:
        source_model.eval()

    repeated_condition = condition.repeat_interleave(samples_per_condition, dim=0)
    if source_model is None:
        source = torch.randn(
            repeated_condition.shape[0],
            target_action.shape[-1],
            device=repeated_condition.device,
            dtype=repeated_condition.dtype,
        )
    else:
        source = source_model.sample(repeated_condition)
    if source_noise_std > 0.0:
        source = source + source_noise_std * torch.randn_like(source)
    prediction = euler_rollout(model, source, repeated_condition, solver_steps)
    prediction = prediction.view(condition.shape[0], samples_per_condition, -1)
    target = target_action[:, None, :]
    per_sample_rmse = (prediction - target).square().mean(dim=-1).sqrt()
    best_rmse = per_sample_rmse.min(dim=1).values
    return {
        "mean_rmse": float(per_sample_rmse.mean()),
        "best_of_4_rmse": float(best_rmse.mean()),
        "success_at_0.10": float((per_sample_rmse[:, 0] < 0.10).float().mean()),
        "success_at_0.20": float((per_sample_rmse[:, 0] < 0.20).float().mean()),
        "best_of_4_success_at_0.10": float((best_rmse < 0.10).float().mean()),
        "best_of_4_success_at_0.20": float((best_rmse < 0.20).float().mean()),
    }


def save_plot(result: dict, output_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    labels = ["Base\nGaussian", "Extra SFT\nGaussian", "Base\nLearned source", "Joint OSD\nLearned source"]
    keys = ["base_gaussian", "matched_sft_gaussian", "base_learned_source", "joint_osd_learned_source"]
    id_values = [result["evaluation"]["id"][key]["mean_rmse"] for key in keys]
    ood_values = [result["evaluation"]["ood"][key]["mean_rmse"] for key in keys]

    positions = torch.arange(len(labels)).numpy()
    width = 0.36
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar(positions - width / 2, id_values, width, label="ID")
    axis.bar(positions + width / 2, ood_values, width, label="OOD")
    axis.set_ylabel("Action RMSE (lower is better)")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_title("Inversion-Privileged On-Sampler Distillation: CPU Toy")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    start_time = time.perf_counter()

    train_condition, train_action = make_dataset(args.train_size, seed=args.seed)
    test_condition, test_action = make_dataset(args.test_size, seed=args.seed + 1)
    ood_condition, ood_action = make_dataset(args.test_size, seed=args.seed + 2, span=1.25)
    train_condition, train_action = train_condition.to(device), train_action.to(device)
    test_condition, test_action = test_condition.to(device), test_action.to(device)
    ood_condition, ood_action = ood_condition.to(device), ood_action.to(device)

    base = VelocityMLP().to(device)
    base_history = train_base(
        base,
        train_condition,
        train_action,
        steps=args.base_steps,
        batch_size=args.batch_size,
    )

    train_inverse_source, _, train_cycle = invert_dataset(
        base,
        train_condition,
        train_action,
        solver_steps=args.solver_steps,
        fixed_point_iterations=args.fixed_point_iterations,
    )
    test_inverse_source, _, test_cycle = invert_dataset(
        base,
        test_condition,
        test_action,
        solver_steps=args.solver_steps,
        fixed_point_iterations=args.fixed_point_iterations,
    )

    learned_source = ConditionalGaussianSource().to(device)
    source_history = train_source(
        learned_source,
        train_condition,
        train_inverse_source,
        steps=args.source_steps,
        batch_size=args.batch_size,
    )
    source_metrics = source_learnability_metrics(learned_source, test_condition, test_inverse_source)

    matched_sft = copy.deepcopy(base)
    matched_sft_history = train_matched_sft(
        matched_sft,
        train_condition,
        train_action,
        steps=args.post_steps,
        batch_size=args.batch_size,
    )

    joint_student = copy.deepcopy(base)
    teacher = copy.deepcopy(base)
    joint_source = copy.deepcopy(learned_source)
    joint_history = train_joint_osd(
        joint_student,
        teacher,
        joint_source,
        train_condition,
        train_action,
        train_inverse_source,
        steps=args.post_steps,
        batch_size=args.batch_size,
        solver_steps=args.solver_steps,
    )

    evaluation = {}
    for split_name, condition, action in [
        ("id", test_condition, test_action),
        ("ood", ood_condition, ood_action),
    ]:
        evaluation[split_name] = {
            "base_gaussian": evaluate_policy(
                base,
                condition,
                action,
                solver_steps=args.solver_steps,
            ),
            "matched_sft_gaussian": evaluate_policy(
                matched_sft,
                condition,
                action,
                solver_steps=args.solver_steps,
            ),
            "base_learned_source": evaluate_policy(
                base,
                condition,
                action,
                solver_steps=args.solver_steps,
                source_model=learned_source,
            ),
            "joint_osd_learned_source": evaluate_policy(
                joint_student,
                condition,
                action,
                solver_steps=args.solver_steps,
                source_model=joint_source,
            ),
        }

    nfe_sweep = {}
    for solver_steps in [1, 2, 4, args.solver_steps, 8]:
        nfe_sweep[str(solver_steps)] = {
            "base_gaussian": evaluate_policy(base, test_condition, test_action, solver_steps=solver_steps),
            "joint_osd_learned_source": evaluate_policy(
                joint_student,
                test_condition,
                test_action,
                solver_steps=solver_steps,
                source_model=joint_source,
            ),
        }

    source_noise_sweep = {}
    for noise_std in [0.0, 0.10, 0.25, 0.50]:
        source_noise_sweep[str(noise_std)] = {
            "base_gaussian": evaluate_policy(
                base,
                test_condition,
                test_action,
                solver_steps=args.solver_steps,
                source_noise_std=noise_std,
            ),
            "joint_osd_learned_source": evaluate_policy(
                joint_student,
                test_condition,
                test_action,
                solver_steps=args.solver_steps,
                source_model=joint_source,
                source_noise_std=noise_std,
            ),
        }

    result = {
        "config": {**vars(args), "output_dir": str(args.output_dir), "resolved_device": str(device)},
        "runtime_seconds": time.perf_counter() - start_time,
        "cycle": {"train": train_cycle, "test": test_cycle},
        "source_learnability": source_metrics,
        "evaluation": evaluation,
        "nfe_sweep": nfe_sweep,
        "source_noise_sweep": source_noise_sweep,
        "training_history": {
            "base": base_history,
            "source": source_history,
            "matched_sft": matched_sft_history,
            "joint_osd": joint_history,
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    torch.save(
        {
            "base": {key: value.detach().cpu() for key, value in base.state_dict().items()},
            "learned_source": {
                key: value.detach().cpu() for key, value in learned_source.state_dict().items()
            },
            "matched_sft": {key: value.detach().cpu() for key, value in matched_sft.state_dict().items()},
            "joint_student": {
                key: value.detach().cpu() for key, value in joint_student.state_dict().items()
            },
            "joint_source": {
                key: value.detach().cpu() for key, value in joint_source.state_dict().items()
            },
        },
        args.output_dir / "models.pt",
    )
    save_plot(result, args.output_dir / "rmse.png")
    return result


def main() -> None:
    args = parse_args()
    result = run(args)
    summary = {
        "runtime_seconds": result["runtime_seconds"],
        "cycle": result["cycle"],
        "source_learnability": result["source_learnability"],
        "id_evaluation": result["evaluation"]["id"],
        "ood_evaluation": result["evaluation"]["ood"],
        "nfe_sweep": result["nfe_sweep"],
        "source_noise_sweep": result["source_noise_sweep"],
        "artifacts": {
            "metrics": str(args.output_dir / "metrics.json"),
            "models": str(args.output_dir / "models.pt"),
            "plot": str(args.output_dir / "rmse.png"),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
