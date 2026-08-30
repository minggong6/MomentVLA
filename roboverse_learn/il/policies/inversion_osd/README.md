# Inversion-Supervised Source and On-Sampler Distillation

This directory contains two levels of validation for the proposal.

1. `toy_experiment.py` is a dependency-light synthetic feasibility test.
2. `posttrain.py` adapts a real repository `fm_unet` checkpoint using its original
   Zarr demonstrations and produces a checkpoint compatible with the existing
   RoboVerse evaluation runner.

The later, simpler adaptive-source/on-sampler experiment and its negative real-task
result are documented in `REAL_TASK_ADAPTIVE_SOURCE_RESULTS.md`.  It uses
`adaptive_policy.py` and `posttrain_adaptive.py`; unlike the inversion experiment
below, it deliberately uses no cached inverse labels or auxiliary losses.

The subsequent strict test that restores exact inverse sources, treats source
selection as its own finite-step flow, and performs privileged OPSD on student-visited
states is documented in `STRICT_OPSD_REAL_TASK_RESULTS.md`.  Its implementation is in
`strict_opsd_policy.py` and `posttrain_strict_opsd.py`.

## Real-policy hypothesis

For every normalized demonstration action chunk `a*`, invert the frozen base flow
under its observation condition to obtain `z*`. Train an observation-conditioned
Gaussian `q_phi(z | o)` on those cached inverse sources. During joint post-training,
sample from `q_phi`, run the actual finite-step midpoint sampler, and supervise the
velocity field on the midpoint states that the student really visits.

The implementation keeps source supervision and action generation coupled through
the following loss:

```text
L = L_OSD(teacher) + 0.75 L_endpoint + 0.15 L_FM + 0.10 L_source_NLL + 0.002 L_source_KL
```

`source_only` deliberately freezes the flow and is the critical negative control.
`matched_sft` receives the same number of additional optimization steps without
inverse-source or OSD supervision.

The joint rollout starts at a sample from the learned conditional source
`q_phi(z | c)`, which is fitted to the cached inverse sources. A frozen copy of the
base velocity field supplies the OSD target at each state visited by the student
midpoint solver. The previous privileged endpoint target remains available with
`--osd-target privileged_endpoint` as an ablation.

## Required three-way post-training run

First train the existing `fm_unet` baseline normally. Then run all methods from the
same checkpoint and with the same step budget:

```bash
BASE=il_outputs/fm_unet/close_box/checkpoints/200.ckpt
CACHE=il_outputs/inversion_osd/close_box/base_inverse_cache.pt

python -m roboverse_learn.il.policies.inversion_osd.posttrain \
  --base-checkpoint "$BASE" \
  --output-checkpoint il_outputs/inversion_osd/close_box/matched_sft.ckpt \
  --method matched_sft --steps 1000

python -m roboverse_learn.il.policies.inversion_osd.posttrain \
  --base-checkpoint "$BASE" \
  --output-checkpoint il_outputs/inversion_osd/close_box/source_only.ckpt \
  --inverse-cache "$CACHE" \
  --method source_only --steps 500

python -m roboverse_learn.il.policies.inversion_osd.posttrain \
  --base-checkpoint "$BASE" \
  --output-checkpoint il_outputs/inversion_osd/close_box/joint.ckpt \
  --inverse-cache "$CACHE" \
  --method joint --source-warmup-steps 500 --steps 1000
```

The default `reverse_midpoint` cache costs one reverse solve per demonstration and
matches the usual flow-reversal approximation. To test exact discrete-solver
inversion, add:

```bash
--inversion-method fixed_point_midpoint --fixed-point-iterations 4
```

Fixed-point inversion is substantially more expensive. Always inspect
`cycle_rmse` in the generated metrics before comparing policies.

Each run writes:

- a standard `.ckpt` containing the converted/post-trained policy;
- a `.metrics.json` with baseline and post-training validation action RMSE;
- for inverse-source methods, a reusable `.pt` inverse cache.

The inverse cache contains `sources` with shape `[N, horizon, action_dim]` and
`trajectories` with shape `[N, solver_steps + 1, horizon, action_dim]`.

The observation encoder is frozen by default so cached inverse labels and visual
conditions remain stable. Use `--train-encoder` only as a later ablation.
`--solver-steps` defaults to the base checkpoint's inference setting, keeping the
comparison solver-matched. Joint training first fits the source head for 500 steps
and then performs the requested 1000 coupled updates; matched SFT receives the same
number of flow-update steps.

## Closed-loop evaluation

Use the repository's normal evaluator on all four checkpoints under identical
conditions:

- original `fm_unet` base;
- `matched_sft.ckpt`;
- `source_only.ckpt`;
- `joint.ckpt`.

Report nominal success and at least one perturbation suite separately. Offline action
RMSE is a debugging metric; the claim requires closed-loop task success, recovery
after perturbation, and no nominal-performance regression.

The evaluation wrapper loads the exact policy architecture stored in each converted
checkpoint, avoiding command-line config mismatches:

```bash
python -m roboverse_learn.il.policies.inversion_osd.evaluate_checkpoint \
  --checkpoint il_outputs/inversion_osd/close_box/joint.ckpt \
  --task close_box --sim mujoco --level 0 --max-demo 50

python -m roboverse_learn.il.policies.inversion_osd.evaluate_checkpoint \
  --checkpoint il_outputs/inversion_osd/close_box/joint.ckpt \
  --task close_box --sim mujoco --level 1 --max-demo 50 \
  --randomization-seed 42
```

## CPU toy

Run from the repository root with an environment that provides PyTorch:

```bash
python -m roboverse_learn.il.policies.inversion_osd.toy_experiment
```

To aggregate repeated toy runs and draw an error-bar plot:

```bash
python -m roboverse_learn.il.policies.inversion_osd.aggregate_results \
  il_outputs/inversion_osd_toy_seed*/metrics.json \
  --output il_outputs/inversion_osd_toy_aggregate/metrics.json \
  --plot il_outputs/inversion_osd_toy_aggregate/rmse_4seeds.png
```
