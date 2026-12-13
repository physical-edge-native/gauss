# Stage 1 at erg's size: the central policy and the set quality Q (2026-12-04)

> **erg commit** (added 2026-12-13, #74): Q and the central runs here were measured on erg's model at erg `7c2f070`. On 2026-12-13
> gauss moved to erg `a8655b5` (heavier body, two more collision boxes; total mass 1.199 to 1.326 kg). They were not re-run; a new Q at erg's size, if wanted, is set again from the central form on the new model.
> See [the check against erg at `a8655b5`](2026-12-13-check-against-erg.md).

Written by an AI assistant (Claude Code) in a scheduled night run. Part of #25. Q was proposed in #25 (comment of
2026-12-03) and **fixed by the maintainer on 2026-12-04: option A** (#25, coordinator's relay).

## Q at erg's size

Measured on the training metrics (`log.jsonl`, with exploration noise) by `gauss.quality`:

| bound | value |
|---|---|
| linear-velocity error (`lin_vel_err`) | ≤ 0.035 m/s (15 % of erg's largest forward command, 0.23 m/s) |
| yaw-rate error (`yaw_rate_err`) | ≤ 0.22 rad/s (about 27 % of erg's largest turn command, 0.8 rad/s) |
| fall rate (`fall_rate`) | ≤ 0.05 |
| held for | 20 consecutive updates (about 0.25 M environment steps) |

```
python -m gauss.quality <sweep dir> --max lin_vel_err=0.035 --max yaw_rate_err=0.22 --max fall_rate=0.05 --hold 20
```

Set from the central policy's runs at gauss `81fcedf` (training code), store commit `c3b9174` of `stage1-runs`.

## The central policy (baseline)

- Spec `sweeps/erg-central.json`: robot erg (erg's model at `7c2f070`), central form, hidden (256, 128, 64), foot
  contact on, 512 environments × 24 steps per update, 4 workers and 4 threads, 20,004,864 environment steps (1,628
  updates) per seed.
- Machine: Linux x86_64 cloud container, 4 threads, Python 3.13, torch 2.15 (CPU), MuJoCo 4.0.1.
- Computation per control step: 57,344 multiply-adds, 57,804 parameters (one controller). At 50 Hz, about 2.9 million
  multiply-adds per second: the load one central computer carries (M1). Too large for the reference microcontroller
  limit of 8,192 parameters.

| seed | steps to Q (M) | CPU h to Q | at the end (20 M): linear error (m/s) | yaw error (rad/s) | fall rate | CPU h, whole run |
|---|---|---|---|---|---|---|
| 0 | 15.5 | 1.82 | 0.025 | 0.149 | 0.000 | 2.33 |
| 1 | 6.9 | 0.73 | 0.019 | 0.110 | 0.000 | 2.12 |
| 2 | 11.9 | 1.43 | 0.023 | 0.138 | 0.000 | 2.40 |
| 3 | 10.9 | 1.15 | 0.024 | 0.131 | 0.000 | 2.11 |
| 4 | 11.5 | 1.38 | 0.022 | 0.127 | 0.000 | 2.42 |
| **mean (sd)** | **11.3 (3.1)** | **1.30 (0.40)** | | | | |

- 5 of 5 seeds reach Q within the budget.
- End-of-run metrics are those of the last update (training rollouts). Evaluated with the mean action on gauss's 8
  fixed commands scaled to erg's ranges, the final policies track to 0.011–0.015 m/s and 0.036–0.068 rad/s with no
  falls (#25, Q proposal).
- K3, gauss's side: `2026-12-03-k3-gauss-side.md` (pending against erg).

## What comes next

The width search of the split form (neighbours only), as written in `docs/design/2026-11-27-expected-differences.md`:
two hidden layers of equal width, from 16 up (16, 32, 48, 64, 128, 256), 5 seeds per width, the same budget,
sensors and runner. A width reaches Q when at least 3 of its 5 seeds do. The search stops at the first such width.
First spec: `sweeps/erg-split-16.json` (983 parameters and 944 multiply-adds per leg controller; 10 message values
sent per leg per step).
