# Control effect study at erg's size: results of the runs (2026-12-13)

> **erg commit** (added 2026-12-13, #74): All runs and faults here were measured on erg's model at erg `7c2f070`. On 2026-12-13
> gauss moved to erg `a8655b5` (heavier body, two more collision boxes; total mass 1.199 to 1.326 kg). The study was not re-run (coordinator's decision on #74); its results stay tied to `7c2f070`.
> See [the check against erg at `a8655b5`](2026-12-13-check-against-erg.md).
>
> **erg model revision 3** (added 2026-12-25, #97): erg#205 makes erg's MuJoCo model revision 3 (fuse and relay holder
> under the torso; body mass 1.3255 to 1.328 kg, centre of mass x 2.0 to 0.5 mm). gauss **stays on revision 2**
> (`a8655b5`) for now. Stage 2b (#95) is running on Go2 and should finish on one unchanged code and model set, so the
> pin does not move in the middle of it (coordinator's default on #97, level 1). Moving the pin to revision 3 will be its own
> pull request between studies; runs already recorded keep the revision they used, and nothing here is re-run.

Written by an AI assistant (Claude Code). Issue #66. Design record: [2026-12-11-effect-study-control](../design/2026-12-11-effect-study-control.md)
(decided 2026-12-12, merged in #67). This record reports every run. It claims no advantage of either form beyond what
the tables show under the shared rule for "differ".

## What was run

- **Robot:** erg's MuJoCo model at erg `7c2f070`.
- **Set-up:** both forms with the same base gait (`--base-gait`, gauss.gait, a classical part) and the same sensors
  (foot contact on).
- **Budget:** 20 M environment steps per run, 5 seeds per setting.
- **Trial settings:** two per form, with equal trials. The second setting was added by the coordinator's decision of
  2026-12-13 on #66, because the split form missed Q at the first.

| setting | spec | CPU h (5 runs) | store commit (`stage1-runs`) |
|---|---|---|---|
| central 256-128-64 | `sweeps/effect-erg-central.json` | 14.9 | `87a7f85` |
| split 32 × 32 per leg | `sweeps/effect-erg-split.json` | 13.8 | `c8434d3` |
| split 64 × 64 per leg | `sweeps/effect-erg-split-64.json` | 14.0 | `56def16` |
| central 512-256-128 | `sweeps/effect-erg-central-512.json` | 14.7 | `c964b9a` |

- **Total:** 57.4 CPU hours.
- **Code:** gauss `c3dd4cd`, `205fc64` and `928bcba`. They differ only by #71's count of operations, which does not change
  training.
- **Tables:** made by `scripts/effect_results.py` from the store. Every value is a training metric (exploration noise
  included), averaged over the 20 updates up to the point named. The rule is the shared one: at least 5 seeds per
  set-up, and per-seed ranges that do not overlap.

## Results

1. **Q (H1 and the search of rule 1.5).**
   - With the base gait, the split form walks, but no seed of either width holds Q for 20 updates: 0 of 5 at 32 × 32,
     0 of 5 at 64 × 64. The search stopped at 64 × 64, as decided.
   - The central form reaches Q in 5 of 5 seeds at 256-128-64, after 6.9–13.0 M steps. At 512-256-128 it reaches Q in
     1 of 5 seeds within the budget.
   - Without a base gait, H1 is unchanged: the split form does not learn a gait from scratch (0 of 5; record of
     2026-12-11, #65).
2. **Equal data (H5).**
   - **First pair (central 256-128-64, split 32 × 32):** the central form's linear and yaw errors are lower at 5, 10
     and 20 M steps (the ranges do not overlap).
   - **Second pair (central 512-256-128, split 64 × 64):** the central form's errors are lower at 5 M steps, and its
     yaw error at 10 M. At 20 M no difference is shown.
   - **Fall rate:** no difference is shown at any point.
3. **Equal computation (H5).** The split form uses fewer training multiply-adds per update, because its actor is
   smaller (the critic is the same).
   - **First pair:** the central form's errors are still lower at every computation point.
   - **Second pair, mixed:**
     - at 6.1 T multiply-adds, the split form's yaw error is lower;
     - at 12.3 T, its linear error and fall rate are lower;
     - at 24.6 T, no difference is shown.
   - This is the expected trade-off: a smaller network does more updates for the same computation. It does not make
     the split form reach Q.
4. **H2 and H3 (computation per device and in total at Q).** These are not testable: no split network within the
   tried widths reached Q. Both widths fit `mlp-actor`'s limit (2,535 and 7,111 parameters per leg, with the base gait's clock as input; corrected 2026-12-13, these were first given without the clock as 2,471 and 6,983). Their computation
   is given in the design record and in `tests/test_computation.py`.
5. **H4 and H6 (faults; section "Faults" below).** These were run on the first pair's final policies, by the
   coordinator's decision of 2026-12-13 on #66. **The split policies are not at Q**, so no difference is a
   like-for-like comparison.
   - **H6, a faulty sensor:** with one leg's sensors frozen or noisy, the other three legs' command deviation shows
     **no difference** between the forms (the ranges overlap). The expectation that the disturbance stays in the
     faulty leg under the split form is **not shown**.
   - **H4, message faults (split only):** at 10 % and 30 % loss and at 2 steps of extra delay, no seed falls. The
     errors grow a little.
     - The threshold "≤ 0.05 falls for ≥ 3 of 5 seeds" is met.
     - The threshold "within Q" is not met, because the split form is not at Q even without faults. Its evaluation
       errors do stay inside Q's numeric bounds.
   - **H4, one leg's controller stopped:** the threshold is no fall in at least 3 of 5 seeds.
     - The central form meets it: 3 of 5 seeds.
     - The split form (not at Q) does not: 1 of 5 seeds.
     - In the central form the fault stands for the part of the one computer that drives that leg. If the whole
       computer stops, the whole robot stops; that is stated, not simulated.

## Per-seed tables

### Q per run

| sweep | seed | Q first held at (update, env steps) | linear error at 20 M | yaw error at 20 M | fall rate at 20 M |
|---|---|---|---|---|---|
| effect-erg-central | 0 | 752, 9,240,576 | 0.024 | 0.133 | 0.009 |
| effect-erg-central | 1 | 564, 6,930,432 | 0.024 | 0.122 | 0.080 |
| effect-erg-central | 2 | 1054, 12,951,552 | 0.028 | 0.144 | 0.029 |
| effect-erg-central | 3 | 814, 10,002,432 | 0.026 | 0.140 | 0.003 |
| effect-erg-central | 4 | 564, 6,930,432 | 0.026 | 0.139 | 0.000 |
| effect-erg-central-512 | 0 | - | 0.034 | 0.190 | 0.000 |
| effect-erg-central-512 | 1 | 1089, 13,381,632 | 0.026 | 0.160 | 0.000 |
| effect-erg-central-512 | 2 | - | 0.033 | 0.196 | 0.064 |
| effect-erg-central-512 | 3 | - | 0.036 | 0.221 | 0.023 |
| effect-erg-central-512 | 4 | - | 0.042 | 0.251 | 0.044 |
| effect-erg-split | 0 | - | 0.035 | 0.180 | 0.033 |
| effect-erg-split | 1 | - | 0.040 | 0.254 | 0.071 |
| effect-erg-split | 2 | - | 0.036 | 0.198 | 0.005 |
| effect-erg-split | 3 | - | 0.040 | 0.227 | 0.076 |
| effect-erg-split | 4 | - | 0.034 | 0.191 | 0.016 |
| effect-erg-split-64 | 0 | - | 0.043 | 0.248 | 0.030 |
| effect-erg-split-64 | 1 | - | 0.041 | 0.290 | 0.053 |
| effect-erg-split-64 | 2 | - | 0.038 | 0.187 | 0.000 |
| effect-erg-split-64 | 3 | - | 0.043 | 0.275 | 0.043 |
| effect-erg-split-64 | 4 | - | 0.039 | 0.224 | 0.000 |

### effect-erg-central against effect-erg-split

| point | measure | effect-erg-central (per seed) | effect-erg-split (per seed) | shared rule |
|---|---|---|---|---|
| 5 M steps | lin_vel_err | 0.037, 0.034, 0.039, 0.035, 0.034 | 0.056, 0.054, 0.060, 0.063, 0.056 | differ (first lower) |
| 5 M steps | yaw_rate_err | 0.248, 0.239, 0.251, 0.232, 0.232 | 0.446, 0.466, 0.460, 0.477, 0.462 | differ (first lower) |
| 5 M steps | fall_rate | 0.027, 0.050, 0.007, 0.000, 0.100 | 0.017, 0.000, 0.000, 0.017, 0.017 | no difference shown |
| 10 M steps | lin_vel_err | 0.027, 0.025, 0.032, 0.026, 0.027 | 0.041, 0.041, 0.044, 0.045, 0.041 | differ (first lower) |
| 10 M steps | yaw_rate_err | 0.172, 0.153, 0.186, 0.152, 0.161 | 0.286, 0.409, 0.408, 0.415, 0.424 | differ (first lower) |
| 10 M steps | fall_rate | 0.005, 0.000, 0.052, 0.050, 0.082 | 0.000, 0.017, 0.022, 0.000, 0.000 | no difference shown |
| 20 M steps | lin_vel_err | 0.024, 0.024, 0.028, 0.026, 0.026 | 0.035, 0.040, 0.035, 0.040, 0.034 | differ (first lower) |
| 20 M steps | yaw_rate_err | 0.133, 0.122, 0.144, 0.140, 0.139 | 0.180, 0.254, 0.198, 0.227, 0.191 | differ (first lower) |
| 20 M steps | fall_rate | 0.009, 0.097, 0.029, 0.053, 0.000 | 0.033, 0.068, 0.005, 0.088, 0.008 | no difference shown |
| 4.8 T multiply-adds (effect-erg-split at 5 M steps; updates 233 / 406) | lin_vel_err | 0.049, 0.047, 0.053, 0.052, 0.050 | 0.056, 0.054, 0.060, 0.063, 0.056 | differ (first lower) |
| 4.8 T multiply-adds (effect-erg-split at 5 M steps; updates 233 / 406) | yaw_rate_err | 0.338, 0.343, 0.346, 0.332, 0.343 | 0.446, 0.466, 0.460, 0.477, 0.462 | differ (first lower) |
| 4.8 T multiply-adds (effect-erg-split at 5 M steps; updates 233 / 406) | fall_rate | 0.106, 0.000, 0.067, 0.000, 0.000 | 0.017, 0.000, 0.000, 0.017, 0.017 | no difference shown |
| 9.7 T multiply-adds (effect-erg-split at 10 M steps; updates 467 / 813) | lin_vel_err | 0.035, 0.032, 0.038, 0.034, 0.033 | 0.041, 0.041, 0.044, 0.045, 0.041 | differ (first lower) |
| 9.7 T multiply-adds (effect-erg-split at 10 M steps; updates 467 / 813) | yaw_rate_err | 0.230, 0.223, 0.233, 0.213, 0.221 | 0.286, 0.409, 0.408, 0.415, 0.424 | differ (first lower) |
| 9.7 T multiply-adds (effect-erg-split at 10 M steps; updates 467 / 813) | fall_rate | 0.166, 0.000, 0.075, 0.000, 0.000 | 0.000, 0.017, 0.022, 0.000, 0.000 | no difference shown |
| 19.3 T multiply-adds (effect-erg-split at 20 M steps; updates 935 / 1627) | lin_vel_err | 0.026, 0.025, 0.032, 0.027, 0.027 | 0.035, 0.040, 0.035, 0.040, 0.034 | differ (first lower) |
| 19.3 T multiply-adds (effect-erg-split at 20 M steps; updates 935 / 1627) | yaw_rate_err | 0.160, 0.142, 0.177, 0.146, 0.157 | 0.180, 0.254, 0.198, 0.227, 0.191 | differ (first lower) |
| 19.3 T multiply-adds (effect-erg-split at 20 M steps; updates 935 / 1627) | fall_rate | 0.000, 0.179, 0.000, 0.008, 0.075 | 0.033, 0.068, 0.005, 0.088, 0.008 | no difference shown |

### effect-erg-central-512 against effect-erg-split-64

| point | measure | effect-erg-central-512 (per seed) | effect-erg-split-64 (per seed) | shared rule |
|---|---|---|---|---|
| 5 M steps | lin_vel_err | 0.060, 0.047, 0.045, 0.053, 0.058 | 0.107, 0.071, 0.078, 0.102, 0.086 | differ (first lower) |
| 5 M steps | yaw_rate_err | 0.365, 0.322, 0.296, 0.330, 0.396 | 0.484, 0.484, 0.485, 0.501, 0.519 | differ (first lower) |
| 5 M steps | fall_rate | 0.033, 0.142, 0.017, 0.045, 0.081 | 0.093, 0.000, 0.085, 0.145, 0.032 | no difference shown |
| 10 M steps | lin_vel_err | 0.047, 0.035, 0.036, 0.043, 0.048 | 0.057, 0.045, 0.051, 0.058, 0.048 | no difference shown |
| 10 M steps | yaw_rate_err | 0.283, 0.228, 0.228, 0.267, 0.324 | 0.428, 0.418, 0.417, 0.464, 0.443 | differ (first lower) |
| 10 M steps | fall_rate | 0.023, 0.066, 0.038, 0.079, 0.016 | 0.008, 0.000, 0.017, 0.000, 0.035 | no difference shown |
| 20 M steps | lin_vel_err | 0.034, 0.026, 0.033, 0.036, 0.042 | 0.043, 0.041, 0.038, 0.043, 0.039 | no difference shown |
| 20 M steps | yaw_rate_err | 0.190, 0.160, 0.196, 0.221, 0.251 | 0.248, 0.290, 0.186, 0.276, 0.224 | no difference shown |
| 20 M steps | fall_rate | 0.000, 0.000, 0.076, 0.023, 0.044 | 0.030, 0.053, 0.000, 0.048, 0.000 | no difference shown |
| 6.1 T multiply-adds (effect-erg-split-64 at 5 M steps; updates 129 / 406) | lin_vel_err | 0.112, 0.104, 0.103, 0.118, 0.130 | 0.107, 0.071, 0.078, 0.102, 0.086 | no difference shown |
| 6.1 T multiply-adds (effect-erg-split-64 at 5 M steps; updates 129 / 406) | yaw_rate_err | 0.561, 0.564, 0.546, 0.576, 0.597 | 0.484, 0.484, 0.485, 0.501, 0.519 | differ (second lower) |
| 6.1 T multiply-adds (effect-erg-split-64 at 5 M steps; updates 129 / 406) | fall_rate | 0.189, 0.167, 0.250, 0.025, 0.437 | 0.093, 0.000, 0.085, 0.145, 0.032 | no difference shown |
| 12.3 T multiply-adds (effect-erg-split-64 at 10 M steps; updates 260 / 813) | lin_vel_err | 0.070, 0.061, 0.061, 0.064, 0.072 | 0.057, 0.045, 0.051, 0.058, 0.048 | differ (second lower) |
| 12.3 T multiply-adds (effect-erg-split-64 at 10 M steps; updates 260 / 813) | yaw_rate_err | 0.419, 0.406, 0.398, 0.394, 0.446 | 0.428, 0.418, 0.417, 0.464, 0.443 | no difference shown |
| 12.3 T multiply-adds (effect-erg-split-64 at 10 M steps; updates 260 / 813) | fall_rate | 0.132, 0.079, 0.092, 0.050, 0.092 | 0.008, 0.000, 0.017, 0.000, 0.035 | differ (second lower) |
| 24.6 T multiply-adds (effect-erg-split-64 at 20 M steps; updates 520 / 1627) | lin_vel_err | 0.056, 0.042, 0.042, 0.050, 0.053 | 0.043, 0.041, 0.038, 0.043, 0.039 | no difference shown |
| 24.6 T multiply-adds (effect-erg-split-64 at 20 M steps; updates 520 / 1627) | yaw_rate_err | 0.340, 0.288, 0.265, 0.314, 0.356 | 0.248, 0.290, 0.186, 0.276, 0.224 | no difference shown |
| 24.6 T multiply-adds (effect-erg-split-64 at 20 M steps; updates 520 / 1627) | fall_rate | 0.037, 0.037, 0.008, 0.103, 0.103 | 0.030, 0.053, 0.000, 0.048, 0.000 | no difference shown |

## Faults (H4 and H6): first pair, final policies; the split policies are not at Q

- **Policies:** central 256-128-64 and split 32 × 32, 5 seeds each, at 20 M steps.
- **Evaluation:** with the mean action (no exploration noise) and each run's own environment (base gait, clock,
  sensors), on gauss.evaluate's 8 commands, 10 s each.
- **Faults:** from 2 s to the end of each episode, on the front-left leg.
- **Fixed before the runs** in `gauss/faults.py`:
  - message loss 10 % and 30 %, and extra delay of 2 steps (split only);
  - the leg's controller stopped, with its targets and messages held;
  - the leg's joint sensors frozen;
  - the leg's joint sensors given Gaussian noise of 0.05 rad, 1.0 rad/s and 0.1 of the force limit.
- **Command deviation:** the root-mean-square difference of a leg's joint targets from the same episode without the
  fault, until the first fall in either episode.
- **Not Q's measure:** these evaluation errors come without exploration noise. They are not Q's training metrics and
  are lower than them.
- **Raw results:** store `stage1-runs`, commit `b0845df`, `effect-faults/`. Code: gauss `c84e232`.

| fault | form | linear error (m/s), per seed | yaw error (rad/s), per seed | falls per minute, per seed |
|---|---|---|---|---|
| none | central | 0.012, 0.015, 0.016, 0.013, 0.015 | 0.049, 0.040, 0.058, 0.055, 0.049 | 0.000, 0.000, 0.000, 0.000, 0.000 |
| none | split (not at Q) | 0.018, 0.024, 0.020, 0.021, 0.021 | 0.071, 0.108, 0.092, 0.097, 0.066 | 0.000, 0.000, 0.000, 0.000, 0.000 |
| loss 10% | central | (no messages) | | |
| loss 10% | split (not at Q) | 0.019, 0.024, 0.019, 0.021, 0.020 | 0.072, 0.109, 0.092, 0.098, 0.068 | 0.000, 0.000, 0.000, 0.000, 0.000 |
| loss 30% | central | (no messages) | | |
| loss 30% | split (not at Q) | 0.020, 0.025, 0.020, 0.021, 0.021 | 0.078, 0.111, 0.095, 0.100, 0.071 | 0.000, 0.000, 0.000, 0.000, 0.000 |
| delay +2 steps | central | (no messages) | | |
| delay +2 steps | split (not at Q) | 0.023, 0.026, 0.022, 0.024, 0.020 | 0.092, 0.109, 0.098, 0.104, 0.088 | 0.000, 0.000, 0.000, 0.000, 0.000 |
| FL controller stopped | central | 0.051, 0.054, 0.049, 0.055, 0.056 | 0.141, 0.127, 0.096, 0.112, 0.097 | 0.750, 0.000, 1.500, 0.000, 0.000 |
| FL controller stopped | split (not at Q) | 0.059, 0.045, 0.054, 0.058, 0.047 | 0.197, 0.188, 0.230, 0.223, 0.171 | 0.750, 3.750, 1.500, 1.500, 0.000 |
| FL sensors frozen | central | 0.021, 0.025, 0.033, 0.023, 0.023 | 0.077, 0.064, 0.081, 0.071, 0.080 | 0.000, 0.000, 0.000, 0.000, 0.000 |
| FL sensors frozen | split (not at Q) | 0.031, 0.035, 0.024, 0.031, 0.027 | 0.127, 0.157, 0.112, 0.123, 0.124 | 0.000, 2.250, 0.000, 0.000, 0.000 |
| FL sensors noisy | central | 0.019, 0.021, 0.022, 0.015, 0.022 | 0.071, 0.058, 0.071, 0.065, 0.064 | 0.000, 0.000, 0.000, 0.000, 0.000 |
| FL sensors noisy | split (not at Q) | 0.022, 0.027, 0.022, 0.025, 0.022 | 0.097, 0.118, 0.103, 0.121, 0.091 | 0.000, 0.000, 0.000, 0.000, 0.000 |

Command deviation (rad) of the other three legs (mean of FR, RR, RL) and of the faulty leg (FL), per seed:

| fault | central: other legs | split (not at Q): other legs | shared rule (other legs) | central: FL | split (not at Q): FL |
|---|---|---|---|---|---|
| FL controller stopped | 0.071, 0.065, 0.061, 0.067, 0.076 | 0.079, 0.052, 0.063, 0.087, 0.055 | no difference shown | 0.151, 0.154, 0.196, 0.189, 0.171 | 0.120, 0.104, 0.107, 0.100, 0.131 |
| FL sensors frozen | 0.045, 0.042, 0.038, 0.041, 0.044 | 0.037, 0.044, 0.042, 0.040, 0.028 | no difference shown | 0.047, 0.051, 0.067, 0.055, 0.053 | 0.063, 0.059, 0.060, 0.052, 0.053 |
| FL sensors noisy | 0.027, 0.028, 0.027, 0.021, 0.028 | 0.024, 0.026, 0.030, 0.029, 0.026 | no difference shown | 0.037, 0.033, 0.038, 0.027, 0.040 | 0.044, 0.046, 0.043, 0.050, 0.042 |

## Limits

- **Training metrics for Q.** The fault evaluation is the only evaluation without exploration noise. It was made on
  policies of which the split ones are not at Q.
- **One fault leg and fixed fault levels.** The faults hit only the front-left leg, with one set of noise levels.
- **One robot and one task:** erg's small robot, with erg's commands. The split form's failure to reach Q here says
  nothing yet about larger robots.
- **Fixed settings:** one budget (20 M steps) and the same PPO settings for every run. A larger budget might change
  the second pair, whose curves had not settled. Only two widths were tried per form.
- **Not measured** (§5 of the shared definitions): delay on hardware, real energy, ease of use.

## Decided

- **Running H4 and H6 on the final policies** (asked here first): yes. Decided by the coordinator on 2026-12-13 (#66,
  comment 7670787976).
