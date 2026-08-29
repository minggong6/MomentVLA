# First Feasibility Experiment

## Question

Can flow inversion provide useful source supervision, and does jointly training the
conditional source and the denoising dynamics improve a finite-step policy without
collecting additional action data?

## Setup

- CPU-only synthetic nonlinear observation-to-action task.
- Four independent random seeds.
- Six-step Euler policy and solver-consistent fixed-point inversion.
- Equal post-training budgets for matched extra flow matching (SFT) and joint
  on-sampler distillation (OSD).
- Joint OSD supervises velocity on student-visited states using the ground-truth
  action as a privileged endpoint. This is an oracle feasibility teacher, not yet a
  deployable robot teacher.

## Four-seed results

| Method | ID action RMSE | Mild-OOD action RMSE |
|---|---:|---:|
| Base, Gaussian source | 0.0559 ± 0.0033 | 0.1078 ± 0.0046 |
| Matched extra SFT | 0.0404 ± 0.0013 | **0.0834 ± 0.0051** |
| Learned inverse source, frozen base | 0.0813 ± 0.0157 | 0.1573 ± 0.0221 |
| Joint OSD + learned source | **0.0303 ± 0.0054** | 0.0842 ± 0.0090 |

Other diagnostics:

- Inversion/reconstruction cycle RMSE: `0.00241 ± 0.00065`.
- The conditional source improves inverse-seed NLL over a standard normal by
  `3.67 ± 1.80`, and its mean explains about `49.6% ± 15.8%` of inverse-seed
  energy relative to predicting zero.
- At the trained six-step solver, joint OSD lowers ID action RMSE by about `45.8%`
  relative to the base and `25.0%` relative to matched extra SFT.
- At one function evaluation, joint OSD lowers RMSE from `0.1685` to `0.1129`.
- Adding source noise with standard deviation `0.5` changes joint RMSE from `0.0303`
  to `0.0319`.

## Interpretation

The experiment rejects the naive version of the hypothesis: an inverse-seed predictor
cannot simply replace Gaussian sampling while the original velocity field is frozen.
The learned source moves the states visited by the solver, so the velocity field must
be adapted on those inference-time states. The positive result is specifically for
joint source/dynamics training.

The result does not yet establish robot success or broad environmental robustness.
Joint training matches, but does not beat, extra SFT on the mild observation-range OOD
split. The next decisive test is the same ablation on a real DP/flow checkpoint with
action chunks, closed-loop perturbations, and success/recovery metrics.
