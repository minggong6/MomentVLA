# Adaptive Source + On-Sampler FM: Real-Task Result

## Bottom line

This experiment does **not** support the current method as a replacement for a
Diffusion/Flow-Matching action head.  Training on the states visited by the deployed
sampler reduces offline action error and one chunk-continuity metric, but does not
increase closed-loop task success.  Learning the source alone is harmful, and joint
source/flow training is no better than updating the flow alone.

The result rejects this particular objective and training recipe.  It does not prove
that every adaptive-source method is impossible.

## Question tested

Can one loss jointly learn (1) an observation-conditioned stochastic source and (2)
the finite-step FM dynamics, while preserving multiple possible sources and removing
the straight-path training versus finite-step inference mismatch?

The learned source is a residual transport of Gaussian noise:

```text
z = eps + beta * tanh(r_phi(c, eps)),     eps ~ N(0, I)
```

It is exactly Gaussian at initialization because the final residual layer is
zero-initialized.  Two source candidates are rolled out through the same four-step
midpoint solver used at inference.  A single soft-min Huber endpoint loss is used:

```text
d_k = Huber(S_theta(z_k, c), a*)
L = -tau * log(mean_k(exp(-d_k / tau)))
```

There are no inversion labels, teacher targets, auxiliary losses, explicit mode
labels, or mode-switch gates.  Therefore this is a teacher-free on-sampler
post-training experiment, not conventional large-teacher OPD.

## Public task and protocol

- Task: RoboVerse/RLBench `close_box`, Franka arm, MuJoCo closed-loop simulation.
- Data: 50 public demonstrations; 9,357 training action chunks.
- Observation/action setup: images and joint positions; horizon 16; 8 observation
  steps; execute 8 actions per query; 9-dimensional action.
- Base policy: repository `fm_unet` checkpoint at epoch 200.
- Solver: four midpoint integration steps, which require eight velocity-network
  evaluations per action chunk.
- Post-training: 500 updates, batch size 6, two source candidates, frozen visual
  encoder, flow LR `1e-5`, source LR `1e-4`, `beta=0.5`.
- Hardware: one RTX 5090.  Each post-training run took 46--60 seconds.
- Closed-loop evaluation: 50 episodes per method, maximum 300 environment steps,
  paired randomization seed 2026 and policy seed 42.
- Offline metrics use the same fixed set of 120 held-out chunks.  They are diagnostic
  metrics, not the main success criterion.

The four controlled methods are:

1. **Base FM:** unchanged Gaussian source and unchanged flow.
2. **Source only:** learn `r_phi`; freeze the base flow.
3. **On-sampler only:** retain the Gaussian source; update the flow through its actual
   midpoint rollout.
4. **Joint:** update the residual source and flow end to end through the same loss.

## Results

### Offline action fit

| Method | Executed-chunk RMSE | Change from base | Full-trajectory RMSE |
|---|---:|---:|---:|
| Base FM | 0.1438 | -- | 0.1492 |
| Source only | 0.1478 | +2.8% | 0.1527 |
| On-sampler only | 0.1120 | -22.1% | 0.1128 |
| Joint | 0.1115 | -22.4% | 0.1119 |

### Closed-loop simulation

| Method | Success | Wilson 95% CI | Chunk-boundary jump | Action acceleration | Query time/chunk |
|---|---:|---:|---:|---:|---:|
| Base FM | 18/50 = 36% | [24.1%, 49.9%] | 0.4246 | 0.3534 | 43.00 ms |
| Source only | 15/50 = 30% | [19.1%, 43.8%] | 0.4586 | 0.3930 | 41.01 ms |
| On-sampler only | 13/50 = 26% | [15.9%, 39.6%] | **0.3360** | 0.3710 | 40.24 ms |
| Joint | 13/50 = 26% | [15.9%, 39.6%] | 0.3800 | 0.4334 | 41.45 ms |

The paired episode transitions relative to the base policy were:

| Method | Base failure -> method success | Base success -> method failure | Exact McNemar p |
|---|---:|---:|---:|
| Source only | 6 | 9 | 0.607 |
| On-sampler only | 6 | 11 | 0.332 |
| Joint | 7 | 12 | 0.359 |

With only 50 episodes, the success-rate decreases are not statistically significant.
However, every point estimate is below the base, so there is no evidence of the
required success improvement.  Query-time differences are ordinary measurement
variation: all methods use the same solver, and the adaptive source does not reduce
network evaluations.

## Interpretation

1. **A learned source cannot be optimized independently of its flow.**  Source-only
   moves probability mass to regions where the frozen velocity field was not trained;
   both offline RMSE and boundary continuity become worse.
2. **Open-loop imitation fit is not a sufficient policy objective.**  On-sampler
   training improves held-out expert-action RMSE by 22% and reduces the boundary jump
   by 21%, yet success drops from 36% to 26%.  Matching an expert endpoint more closely
   can remove diverse or corrective behavior needed after closed-loop deviations.
3. **The adaptive source supplies almost no additional benefit.**  Joint RMSE improves
   only 0.4% relative to on-sampler-only, while success is identical and acceleration
   is worse.
4. **The soft-min objective introduces a candidate-selection mismatch.**  Training
   rewards the best of two seeds, but deployment samples one seed without a critic that
   can identify the better rollout.  Multimodality cannot be made useful merely by
   allowing several source samples; it also needs a proper distribution objective or
   a deployable selection rule.

## Decision

Do not scale this exact source-plus-endpoint-loss recipe to a large VLA action expert.
The useful signal worth retaining is narrower: training on finite-step sampler states
can improve action fit and chunk-boundary continuity.  A next experiment should only
proceed after replacing best-of-K endpoint regression with an inference-consistent
distribution/selection objective and adding a closed-loop-aware signal; otherwise it
will likely repeat the same offline-metric improvement without task-success gain.

Raw training metrics and simulator logs are under
`results/close_box_20260829/`.

## DiffusionOPSD-style follow-up

The repository now includes a separate, inference-consistent post-training
variant in `diffusion_opsd_policy.py` and `posttrain_diffusion_opsd.py`.  It is
kept separate from the strict OPSD implementation above.  Its loop is:

1. Freeze a behavior snapshot and roll it out with the deployed midpoint
   solver, including the learned source flow.
2. Build bounded privileged velocity targets from the frozen base teacher and
   the cached inversion trajectory.
3. Fit the student for a finite number of inner updates on the detached states
   visited by that snapshot, then refresh the snapshot with EMA.

This is still offline: observations and inverse trajectories come only from
the demonstration dataset.  "On-policy" refers to the internal sampler states,
not to collecting new robot-environment rollouts.  The implementation records
both the target correction and the loss reduction actually realized on the
fixed behavior queries, so an offline fit improvement is not confused with a
closed-loop success improvement.

Example server command (outputs should remain under `/data`):

```bash
PYTHONUNBUFFERED=1 TMPDIR=/data/jhr/tmp_diffusion_opsd \
python -m roboverse_learn.il.policies.inversion_osd.posttrain_diffusion_opsd \
  --base-checkpoint /data/jhr/runs/inversion_osd_real/posttrain_small/base_nfe4.ckpt \
  --output-checkpoint /data/jhr/runs/inversion_osd_real/diffusion_opsd_ema_20260830/diffusion_opsd_ema.ckpt \
  --reference-cache /data/jhr/runs/inversion_osd_real/e2e_joint_20260830/reference_cache_1024.pt \
  --outer-steps 100 --inner-steps 5 --batch-size 6 --max-cache-samples 1024 \
  --solver-steps 4 --source-solver-steps 2 --behavior-ema-decay 0.95 \
  --correction-gain 1.0 --max-correction-norm 0.25
```

### First real-task result

The first full run used 100 outer iterations, five inner updates per iteration,
1,024 cached inverse references, four action-flow midpoint steps, and the same
50-demo `close_box` evaluation protocol as the strict ablations:

| Method | Success | Boundary jump | Action acceleration | Query time/chunk |
|---|---:|---:|---:|---:|
| Base FM | 15/50 = 30% | 0.4210 | 0.3485 | 44.87 ms |
| Inversion source only | 9/50 = 18% | 0.2789 | 0.2545 | 56.42 ms |
| Strict OPSD only | 7/50 = 14% | 0.5194 | 0.7256 | 41.82 ms |
| Strict joint | 8/50 = 16% | 0.3553 | 0.4969 | 59.74 ms |
| DiffusionOPSD-style | **14/50 = 28%** | **0.3118** | **0.2718** | 57.43 ms |

The new method reduced held-out executed-chunk RMSE from `0.1438` to `0.1307`
and improved both continuity diagnostics, but was two percentage points below
the Base success rate.  With 50 episodes this difference is not evidence of a
statistically reliable degradation or improvement; the important conclusion is
that offline action fit and smoother chunk transitions did not translate into
higher closed-loop success.  The run therefore supports retaining the
fixed-query/EMA implementation as a clean test bed, but not claiming a task
success gain from this first correction target.

Artifacts are under
`/data/jhr/runs/inversion_osd_real/diffusion_opsd_ema_20260830/` on `jhr`, with
the checkpoint in `diffusion_opsd_ema.ckpt`, training metrics in
`diffusion_opsd_ema.metrics.json`, and the 50-demo log in `eval50/eval.log`.

## Pure DiffusionOPSD ablation

The inversion source and privileged correction were then removed entirely.  The
pure variant has one action Flow, starts every rollout from Gaussian noise, and
uses only sampler-state distillation.  A frozen teacher uses eight midpoint
steps while the student and behavior snapshot use four.  The teacher's
high-step endpoint is converted to a remaining-time average velocity at each
detached behavior query.  This teacher/student step-count difference is
necessary: if an identical four-step student is initialized from the same
teacher and is asked to match the teacher's instantaneous velocity, the loss is
exactly zero and no training can occur.

The run used 100 outer iterations, five inner updates, all 9,357 training
chunks, and the same 50-demo evaluation protocol:

| Method | Success | Boundary jump | Action acceleration | Query time/chunk |
|---|---:|---:|---:|---:|
| Base FM | 15/50 = 30% | 0.4210 | 0.3485 | 44.87 ms |
| Pure DiffusionOPSD | **20/50 = 40%** | 0.4689 | 0.4060 | 78.05 ms |

The offline executed-chunk RMSE changed from `0.1438` to `0.1481`, so the
improvement did not come from lower held-out action error.  On the paired
episodes, pure DiffusionOPSD changed 9 Base failures into successes and 4 Base
successes into failures; the exact McNemar test gives `p=0.267`.  This is a
promising but inconclusive 10-point estimate from 50 episodes.  More
importantly, the continuity metrics became worse, so this version should not be
described as a smoothness improvement.  It suggests that sampler-state
distillation may improve task outcomes through a different change in the
action field, while also showing that endpoint distillation alone does not
control chunk-to-chunk jumps.

Pure implementation files are
`pure_diffusion_opsd_policy.py`, `posttrain_pure_diffusion_opsd.py`, and
`test_pure_diffusion_opsd.py`.  Its checkpoint and evaluation log are under
`/data/jhr/runs/inversion_osd_real/pure_diffusion_opsd_20260830/` on `jhr`.
