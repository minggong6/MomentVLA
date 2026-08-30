# Strict Inversion-Privileged OPSD: Corrected Real-Task Result

> These are the post-fix results from the four-way comparison. In `joint`, the
> action-flow OPSD loss is backpropagated through the composed action rollout and
> into the learned source flow. Teacher velocities and cached inverse/reference
> states remain stop-gradient.

## Conclusion

The strict proposal is implemented and evaluated on a real RoboVerse task. It
improves held-out expert-action fit and makes source selection part of the
inference-consistent sampling chain, but it does **not** improve closed-loop task
success. On the paired 50-episode `close_box` evaluation, Base succeeds in 30%
of episodes and corrected end-to-end joint succeeds in 16%.

This is a stronger negative result than the earlier endpoint-only experiment:
the run includes solver-consistent inversion, a frozen privileged reference
trajectory, and supervision on states visited by the student sampler. The failure
therefore cannot be attributed only to omitting inversion or using a terminal loss.

## Exact method tested

### 1. Frozen, solver-consistent inversion

For every normalized expert action chunk `a*`, the frozen base action flow is
inverted through the exact four-step explicit-midpoint map:

```text
z* = Inv_midpoint(theta_base, a*, c)
```

Each implicit inverse step uses 12 fixed-point iterations. Forward sampling from
the recovered `z*` caches the frozen reference endpoints and midpoint states.

- Cached chunks: 1,024
- Inversion cycle RMSE: 0.00683
- Maximum absolute cycle error: 0.21869
- Inverse-source RMS: 0.56591
- Cache construction: 51.4 seconds on one RTX 5090

The low cycle RMSE rules out invalid inversion as the main failure cause.

### 2. Source selection is a denoising process

A compact source flow transports fresh Gaussian noise to the inverse-source
distribution before the action flow is run:

```text
eps --source flow--> z_hat --action flow--> a_hat
```

The source flow is trained on states visited by its deployed two-step midpoint
solver. At a student query state `s_t`, its privileged target is

```text
u_target = (z* - eps) + lambda * (s_ref(t) - s_t)
s_ref(t) = (1 - t) * eps + t * z*
```

### 3. Action-flow OPSD

The student rolls out from its current source. At every start and midpoint state
`x_t`, the target is

```text
v_target = v_frozen_teacher(x_t, t, c)
           + lambda * (x_ref(t) - x_t)
```

`x_ref(t)` is the corresponding frozen trajectory state obtained from `z*`. This
is a local trajectory correction, not the aggressive endpoint oracle
`(a* - x_t) / (1 - t)`.

In the corrected joint run, the composed source-to-action sampler remains
differentiable. The action-flow OPSD gradient passes through the action rollout
and into the source flow. Source-only and OPSD-only retain their intended freeze
boundaries.

## Controlled ablations

All post-training runs use 500 updates, batch size 6, a frozen visual encoder, the
same data and seed, source LR `1e-4`, action LR `1e-5`, and correction gain 1.0.

1. **Base FM:** standard Gaussian source and unchanged action flow.
2. **Inverse source only:** trained source flow followed by the frozen base action
   flow.
3. **OPSD only:** standard Gaussian source followed by the OPSD-updated action
   flow.
4. **Joint:** initialized from the trained inverse-source cold start, then jointly
   updates source and action flows.

## Offline action fit

| Method | Executed-chunk RMSE | Change from Base | Full-trajectory RMSE |
|---|---:|---:|---:|
| Base FM | 0.1438 | -- | 0.1492 |
| Inverse source only | **0.1176** | **-18.2%** | 0.1236 |
| OPSD only | 0.1429 | -0.6% | 0.1478 |
| Strict joint | 0.1189 | -17.3% | **0.1178** |

The corrected joint run reduces source endpoint RMSE from 1.16 at the first logged
step to **0.627** at step 500, while OPSD loss falls to **0.0966**. Source-only
ends at source endpoint RMSE **0.926**; OPSD-only ends at OPSD loss **0.1498**.
Thus the action OPSD gradient changes the source-flow solution instead of merely
updating the action flow beside it.

## Paired closed-loop simulation

The public RoboVerse `close_box` task uses a Franka arm in MuJoCo. Every method is
evaluated with the same 50 randomized initial states, `randomization_seed=2026`,
`policy_seed=42`, level 0, and a maximum of 300 environment steps.

| Method | Success | Wilson 95% CI | Mean step delta | Boundary jump | Acceleration | Query/chunk |
|---|---:|---:|---:|---:|---:|---:|
| Base FM | **15/50 = 30%** | [19.1%, 43.8%] | 0.2088 | 0.4210 | 0.3485 | 44.87 ms |
| Inverse source only | 9/50 = 18% | [9.8%, 30.8%] | 0.1513 | **0.2789** | **0.2545** | 56.42 ms |
| OPSD only | 7/50 = 14% | [7.0%, 26.2%] | 0.4207 | 0.5194 | 0.7256 | 41.82 ms |
| Strict joint | 8/50 = 16% | [8.3%, 28.5%] | 0.2783 | 0.3553 | 0.4969 | 59.74 ms |

All four rows above were produced by the current evaluation runner. The Base
rerun uses the same checkpoint, episode seed, and simulator settings as the three
post-trained variants.

Paired transitions relative to Base, using the same episode ordering, are:

| Method | Base failure -> method success | Base success -> method failure | Exact McNemar p |
|---|---:|---:|---:|
| Inverse source only | 7 | 13 | 0.263 |
| OPSD only | 4 | 12 | 0.077 |
| Strict joint | 5 | 12 | 0.143 |

None of these paired changes is significant at 0.05 with only 50 episodes. The
point estimates nevertheless all move below Base, so this experiment gives no
evidence of a nominal success improvement.

## What the result means

1. **The inversion itself works.** Expert chunks round-trip through the deployed
   solver with RMSE **0.00683**. The failure is downstream of inversion accuracy.
2. **Inverse seeds improve imitation but are brittle in closed loop.** They reduce
   held-out action RMSE and make actions smoother, yet lose 12 percentage points
   of nominal success versus Base. The source network must infer a precise,
   model-bound latent from observations that can become off-distribution after an
   early control error.
3. **The inverse-source distribution is contracted.** Its RMS is **0.566**, versus
   about 1 for the standard Gaussian source. Replacing the Gaussian removes the
   diversity and recovery behavior learned by the base action flow.
4. **Privileged OPSD without environment on-policy observations is aggressive.**
   OPSD-only has the largest boundary jump and acceleration and reaches only 14%
   success. Local corrections around expert reference trajectories do not cover
   every state reached after deployment errors.
5. **Joint training trades the two failure modes.** OPSD recovers some source-only
   failures and source training suppresses OPSD's excessive action changes, but
   the compromise remains below Base and is about 33% slower per policy query.

## Decision

The strict recipe should not be scaled to a large VLA action expert in its current
form. It successfully couples source selection and denoising in one
inference-consistent chain, and it trains a better offline imitation model, but
expert-only inverse trajectories optimize imitation and continuity rather than
closed-loop recoverability. This method is deliberately an offline improvement
using existing demonstrations; it does not claim to solve observation OOD caused
by environment interaction.

Strict-method raw metrics and simulator logs are stored under
`/data/jhr/runs/inversion_osd_real/e2e_joint_20260830/` on the experiment server.
