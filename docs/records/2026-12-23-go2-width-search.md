# Stage 2 at Go2's size: the width search of both forms (2026-12-23)

Written by an AI assistant (Claude Code) in a scheduled night run. Part of #76. It follows
[the central form and Q](2026-12-14-go2-central-and-q.md). The order of runs is set in
[the stage-2 design](../design/2026-12-13-go2-stage2.md), section 5.

## Summary

- **Split form (neighbours only): Q was reached at none of the 6 widths tried** (16, 32, 48, 64, 128 and 256 per
  hidden layer). 0 of 30 seeds reached Q.
- **Central form: Q was reached at 256-128-64 only** (3 of 5 seeds). It reached Q in 0 of 3 seeds at 128-128 and
  in 1 of 4 seeds at 64-64. The search stopped after these two misses in a row (the stop rule below).
- **The central widths below 256-128-64 were stopped early and are not fully measured.** 128-128 has 3 of 5 seeds
  and 64-64 has 4 of 5. 48-48, 32-32 and 16-16 were not run.
- Every seed that missed Q, split or central, ends with a linear error of about 0.40–0.47 m/s. A robot standing
  still has about 0.44 m/s on these commands. So these seeds learned to stand and did not walk.
- All of this holds under one training setting (below). It is not a finding about the split form in general.

## Set-up (the same for every run)

- Robot Go2 (MuJoCo Menagerie at the commit pinned in `gauss/models.py`). Foot contact on. Entropy coefficient 0.
  Every action std is bounded at 1.0. 512 environments × 24 steps per update. 4 workers and 4 threads.
  50,012,160 environment steps (4,070 updates) per seed. The critic is 256-128-64 in both forms.
- Split form: one controller per leg (4 controllers with the same weights). Each sees its own leg, its neighbours'
  messages and the body sensors. Central form: one controller for the whole robot.
- Q: `lin_vel_err` ≤ 0.25 m/s, `yaw_rate_err` ≤ 0.20 rad/s and `fall_rate` ≤ 0.10, held for 20 consecutive updates.
  A set-up reaches Q when at least 3 of its 5 seeds do. Checked with
  `python -m gauss.quality <dir> --max lin_vel_err=0.25 --max yaw_rate_err=0.20 --max fall_rate=0.10 --hold 20`.
- Specs: `sweeps/go2-split-{16,32,48,64,128,256}.json`, `sweeps/go2-central-128.json` and `sweeps/go2-central-64.json`.
- gauss commits in the runs' `config.json` files: `a6c744c`, `f4a19a6`, `7e46547`, `72eb720`, `866c365`, `8165d99`,
  `2d130eb`, `b52036f` and `9c35e9d`. No file in `gauss/` or `scripts/` changes between `a6c744c` and `9c35e9d`
  (`git diff --stat a6c744c 9c35e9d -- gauss scripts` is empty). Runs that were resumed after a stop continue from
  `last.pt` at a later one of these commits.
- Results: the `stage1-runs` branch, at commit `6abe95c`. Each run's directory has `config.json`, `log.jsonl` and
  `done.json`.
- Machine: Linux x86_64 cloud container, 4 threads, CPU only.

## Size of each controller

Multiply-adds and parameters per control step for the whole robot, from `computation` in `config.json` (the
activations are not counted):

| set-up | layers of one controller | parameters (distinct) | multiply-adds per step |
|---|---|---|---|
| split 16 | 36-16-16-7 | 983 | 3,776 |
| split 32 | 36-32-32-7 | 2,471 | 9,600 |
| split 48 | 36-48-48-7 | 4,471 | 17,472 |
| split 64 | 36-64-64-7 | 6,983 | 27,392 |
| split 128 | 36-128-128-7 | 22,151 | 87,552 |
| split 256 | 36-256-256-7 | 77,063 | 306,176 |
| central 256-128-64 | 61-256-128-64-12 | 57,804 | 57,344 |
| central 128-128 | 61-128-128-12 | 25,996 | 25,728 |
| central 64-64 | 61-64-64-12 | 8,908 | 8,768 |

The split robot runs 4 copies of one controller, so it holds 4 times the distinct parameters in memory.

## Every seed

Values are from the last logged update (update 4,070), with exploration noise. Single-update fall rates are noisy;
Q uses the 20-update hold. "Lin" is the linear-velocity error in m/s and "yaw" is the yaw-rate error in rad/s.

### Split form

| width | seed | lin | yaw | fall rate | CPU h | Q |
|---|---|---|---|---|---|---|
| 16 | 0 | 0.448 | 0.244 | 0.000 | 8.3 | no |
| 16 | 1 | 0.470 | 0.252 | 0.000 | 9.0 | no |
| 16 | 2 | 0.440 | 0.257 | 0.150 | 9.6 | no |
| 16 | 3 | 0.436 | 0.253 | 0.000 | 8.7 | no |
| 16 | 4 | 0.436 | 0.257 | 0.000 | 9.9 | no |
| 32 | 0 | 0.440 | 0.254 | 0.227 | 11.4 | no |
| 32 | 1 | 0.443 | 0.256 | 0.083 | 11.7 | no |
| 32 | 2 | 0.456 | 0.249 | 0.000 | 11.1 | no |
| 32 | 3 | 0.467 | 0.252 | 0.000 | 11.7 | no |
| 32 | 4 | 0.424 | 0.252 | 0.000 | 9.4 | no |
| 48 | 0 | 0.461 | 0.256 | 0.143 | 9.5 | no |
| 48 | 1 | 0.463 | 0.254 | 0.077 | 11.1 | no |
| 48 | 2 | 0.442 | 0.247 | 0.000 | 11.5 | no |
| 48 | 3 | 0.404 | 0.250 | 0.000 | 12.5 | no |
| 48 | 4 | 0.461 | 0.244 | 0.000 | 14.0 | no |
| 64 | 0 | 0.454 | 0.271 | 0.167 | 13.9 | no |
| 64 | 1 | 0.458 | 0.247 | 0.083 | 14.0 | no |
| 64 | 2 | 0.439 | 0.261 | 0.333 | 12.4 | no |
| 64 | 3 | 0.449 | 0.262 | 0.000 | 11.1 | no |
| 64 | 4 | 0.426 | 0.248 | 0.000 | 13.0 | no |
| 128 | 0 | 0.428 | 0.270 | 0.273 | 12.9 | no |
| 128 | 1 | 0.452 | 0.274 | 0.238 | 14.2 | no |
| 128 | 2 | 0.438 | 0.268 | 0.059 | 14.0 | no |
| 128 | 3 | 0.448 | 0.264 | 0.000 | 12.4 | no |
| 128 | 4 | 0.433 | 0.272 | 0.100 | 14.0 | no |
| 256 | 0 | 0.438 | 0.276 | 0.118 | 17.3 | no |
| 256 | 1 | 0.454 | 0.260 | 0.000 | 21.5 | no |
| 256 | 2 | 0.446 | 0.262 | 0.500 | 18.5 | no |
| 256 | 3 | 0.467 | 0.272 | 0.000 | 19.4 | no |
| 256 | 4 | 0.433 | 0.260 | 0.000 | 22.1 | no |

Range of the final linear error over all 30 split seeds: 0.404–0.470 m/s.

### Central form

256-128-64 is from [the earlier record](2026-12-14-go2-central-and-q.md).

| hidden | seed | lin | yaw | fall rate | CPU h | Q (steps to Q, CPU h to Q) |
|---|---|---|---|---|---|---|
| 256-128-64 | 0 | 0.163 | 0.116 | 0.000 | 9.9 | yes (9.1 M, 1.91) |
| 256-128-64 | 1 | 0.434 | 0.235 | 0.200 | 10.9 | no |
| 256-128-64 | 2 | 0.172 | 0.136 | 0.125 | 10.7 | yes (20.3 M, 4.55) |
| 256-128-64 | 3 | 0.177 | 0.137 | 0.143 | 11.0 | yes (21.9 M, 5.13) |
| 256-128-64 | 4 | 0.443 | 0.178 | 0.067 | 10.9 | no |
| 128-128 | 0 | 0.416 | 0.236 | 0.000 | 18.4 | no |
| 128-128 | 1 | 0.443 | 0.236 | 0.000 | 17.4 | no |
| 128-128 | 2 | 0.445 | 0.202 | 0.182 | 16.9 | no |
| 128-128 | 3 | — | — | — | — | not run (deviation 1) |
| 128-128 | 4 | — | — | — | — | not run (deviation 1) |
| 64-64 | 0 | 0.434 | 0.193 | 0.056 | 15.5 | no |
| 64-64 | 1 | 0.187 | 0.131 | 0.062 | 15.0 | yes (about 23.7 M, 7.47) |
| 64-64 | 2 | 0.439 | 0.216 | 0.286 | 15.0 | no |
| 64-64 | 3 | 0.461 | 0.201 | 0.053 | 16.3 | no |
| 64-64 | 4 | — | — | — | — | not run (deviation 2) |

CPU hours differ between batches of runs: the 256-128-64 runs took about 10–11 h, the smaller 128-128 runs about
17–18 h. The cause was not examined, so CPU hours are not used to compare the controllers. Steps to Q measure
learning speed.

## Where the search stopped, and the deviations from the design

The design (section 5, step 4) gives both forms the same number of width settings. The split form reached Q at no
width, so the number is the 6 widths it was given. The central form would then run at 6 widths: 256-128-64,
128-128, 64-64, 48-48, 32-32 and 16-16.

- **Stop rule (coordinator, 2026-12-22, on #76).** The central form goes down the list and stops after two widths
  in a row where fewer than 3 of 5 seeds reach Q. 128-128 and 64-64 are those two widths, so 48-48, 32-32 and
  16-16 were not run. **The central form was run at 3 width settings, not 6.** How the narrower central widths
  would do was not tested.
- **Deviation 1 (coordinator, 2026-12-22).** 128-128: 0 of 3 seeds reached Q. Seeds 3 and 4 were not run because
  they cannot change the verdict. Seed 3 was stopped at update 5. They can be run later if CPU time is left before
  2027-01-24.
- **Deviation 2 (coordinator, 2026-12-23).** 64-64: 1 of 4 seeds reached Q. Seed 4 was not run because 64-64 can no longer reach 3 of
  5. It can be run later on the same terms.

## What this shows and what it does not

- Under this training setting, the split form did not leave the standing solution at any width up to 256 per
  layer. Its largest controller (306,176 multiply-adds per step) does more computation than the central 256-128-64
  (57,344), which reached Q.
- The central form also stays standing in many seeds: 2 of 5 at 256-128-64, all 3 at 128-128 and 3 of 4 at 64-64.
  So the standing solution is a problem of exploration under this setting for both forms. The split form met it
  in every seed.
- The training setting was fixed before the split runs and is the same for both forms (gal §1.3). This record does
  not show how either form does under another setting, for example with an entropy bonus, other noise bounds or a
  longer budget.
- Q measures velocity tracking and falls only. The limits of the central baseline's gaits are in
  [the earlier record](2026-12-14-go2-central-and-q.md).
- The split yaw errors (0.244–0.276 rad/s) are above the 0.20 rad/s bound in every seed, at every width.
