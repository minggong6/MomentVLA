"""Aggregate repeated toy experiments into mean and standard deviation metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    return parser.parse_args()


def get_path(payload: Dict[str, Any], path: str) -> float:
    value = payload
    for key in path.split("/"):
        value = value[key]
    return float(value)


def summarize(payloads: List[Dict[str, Any]], path: str) -> Dict[str, Any]:
    values = [get_path(payload, path) for payload in payloads]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / max(len(values) - 1, 1)
    return {"mean": mean, "std": math.sqrt(variance), "values": values}


def save_plot(result: Dict[str, Any], output_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    methods = [
        ("Base\nGaussian", "base_gaussian"),
        ("Extra SFT\nGaussian", "matched_sft_gaussian"),
        ("Base\nLearned source", "base_learned_source"),
        ("Joint OSD\nLearned source", "joint_osd_learned_source"),
    ]
    positions = np.arange(len(methods))
    width = 0.36
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for offset, split, label in [(-width / 2, "id", "ID"), (width / 2, "ood", "Mild OOD")]:
        summaries = [
            result["metrics"][f"evaluation/{split}/{method}/mean_rmse"] for _, method in methods
        ]
        axis.bar(
            positions + offset,
            [summary["mean"] for summary in summaries],
            width,
            yerr=[summary["std"] for summary in summaries],
            capsize=4,
            label=label,
        )
    axis.set_ylabel("Action RMSE (lower is better)")
    axis.set_xticks(positions)
    axis.set_xticklabels([label for label, _ in methods])
    axis.set_title("Inversion-Privileged On-Sampler Distillation (4 seeds)")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    payloads = [json.loads(path.read_text()) for path in args.metrics]
    tracked_paths = [
        "cycle/test/cycle_rmse",
        "source_learnability/nll_improvement",
        "source_learnability/inverse_seed_mean_r2_vs_zero",
    ]
    for split in ["id", "ood"]:
        for method in [
            "base_gaussian",
            "matched_sft_gaussian",
            "base_learned_source",
            "joint_osd_learned_source",
        ]:
            tracked_paths.append(f"evaluation/{split}/{method}/mean_rmse")
            tracked_paths.append(f"evaluation/{split}/{method}/success_at_0.10")
    for nfe in ["1", "2", "4", "6", "8"]:
        for method in ["base_gaussian", "joint_osd_learned_source"]:
            tracked_paths.append(f"nfe_sweep/{nfe}/{method}/mean_rmse")
    for noise_std in ["0.0", "0.1", "0.25", "0.5"]:
        for method in ["base_gaussian", "joint_osd_learned_source"]:
            tracked_paths.append(f"source_noise_sweep/{noise_std}/{method}/mean_rmse")

    result = {
        "num_runs": len(payloads),
        "inputs": [str(path) for path in args.metrics],
        "metrics": {path: summarize(payloads, path) for path in tracked_paths},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.plot is not None:
        save_plot(result, args.plot)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
