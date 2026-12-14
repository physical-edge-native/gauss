# Stage 2 at Go2's size: the central form and the set quality Q (2026-12-14)

Written by an AI assistant (Claude Code) in a scheduled night run. Part of #76. Q was proposed on #76 (comment
7705895206) and **fixed by the coordinator on 2026-12-14: option A** (#76, comment 7705903421; level 1 under pena-meta
`decisions/2026-12-13-coordinator-decides-except-spending.md`; the maintainer can overrule it there).

**Q was set after the five central runs and before any split run. It is not changed after split results are seen.**
Choosing it after the central runs does not change the count of central seeds that reach it: every option proposed
gives 3 of 5 (see below).

## Q at Go2's size

Measured on the training metrics (`log.jsonl`, with exploration noise) by `gauss.quality`:

| bound | value |
|---|---|
| linear-velocity error (`lin_vel_err`) | ≤ 0.25 m/s (25 % of Go2's largest forward command, 1.0 m/s) |
| yaw-rate error (`yaw_rate_err`) | ≤ 0.20 rad/s (40 % of Go2's largest turn command, 0.5 rad/s) |
| fall rate (`fall_rate`) | ≤ 0.10 |
| held for | 20 consecutive updates (about 0.25 M environment steps) |

```
python -m gauss.quality <sweep dir> --max lin_vel_err=0.25 --max yaw_rate_err=0.20 --max fall_rate=0.10 --hold 20
```

**Counting seeds:** a set-up (central or a split width) reaches Q when at least 3 of its 5 seeds do. For every
set-up, the record gives the number of seeds that reach Q and the steps to Q of each of them. Seeds that do not
reach Q are reported as results and are not dropped.

The bounds are looser, as a share of the largest commands, than at erg's size (15 % and about 27 %). At Go2's size
a robot that stands still has a linear error of about 0.44 m/s on the training commands, so 0.25 m/s still requires
walking.

## The central form (baseline)

- Specs: `sweeps/go2-central-pilot-2.json` (seed 0) and `sweeps/go2-central.json` (seeds 1–4). Robot Go2 (MuJoCo
  Menagerie at the commit pinned in `gauss/models.py`), central form, hidden (256, 128, 64), foot contact on,
  entropy coefficient 0, every action std bounded at 1.0, 512 environments × 24 steps per update, 4 workers and 4
  threads, 50,012,160 environment steps (4,070 updates) per seed. The budget and the training setting are set in
  [the stage-2 design](../design/2026-12-13-go2-stage2.md).
- gauss commits in the runs' `config.json`: `fbfe899` (seed 0), `c6feed0` (seed 1), `9a23b3b` (seeds 2–4; seed 1
  was resumed at it). Between these commits only sweep specs and documents changed; `gauss/` and `scripts/` are the
  same.
- Results: `stage1-runs` branch, `go2-central-pilot-2/` (commit `b5c2eb7`) and `go2-central/` (commit `9c470fb`).
- Machine: Linux x86_64 cloud container, 4 threads, Python 3.13, torch 2.15 (CPU), MuJoCo 4.0.1.
- Computation per control step: 57,344 multiply-adds, 57,804 parameters (one controller).

| seed | reaches Q | steps to Q (M) | CPU h to Q | at the end (last update): linear error (m/s) | yaw error (rad/s) | fall rate | CPU h, whole run |
|---|---|---|---|---|---|---|---|
| 0 | yes | 9.1 | 1.91 | 0.163 | 0.116 | 0.000 | 9.9 |
| 1 | **no** (stays standing) | — | — | 0.434 | 0.235 | 0.200 | 10.9 |
| 2 | yes | 20.3 | 4.55 | 0.172 | 0.136 | 0.125 | 10.7 |
| 3 | yes | 21.9 | 5.13 | 0.177 | 0.137 | 0.143 | 11.0 |
| 4 | **no** (stays standing) | — | — | 0.443 | 0.178 | 0.067 | 10.9 |
| **seeds reaching Q: mean (sd)** | **3 of 5** | **17.1 (7.0)** | **3.86 (1.72)** | | | | |

**The central form reaches Q at Go2's size (3 of 5 seeds).** The end-of-run fall rates of single updates are noisy
(few episodes end in one update); Q uses the 20-update hold.

Learning curves (each seed's mean over the 50 updates up to the point; linear error m/s / yaw error rad/s / fall
rate):

| seed | ¼ budget (12.5 M) | ½ budget (25 M) | end (50 M) |
|---|---|---|---|
| 0 | 0.204 / 0.153 / 0.029 | 0.180 / 0.139 / 0.114 | 0.155 / 0.116 / 0.017 |
| 1 | 0.430 / 0.253 / 0.053 | 0.419 / 0.258 / 0.149 | 0.431 / 0.243 / 0.077 |
| 2 | 0.443 / 0.242 / 0.079 | 0.191 / 0.167 / 0.038 | 0.173 / 0.143 / 0.058 |
| 3 | 0.444 / 0.249 / 0.110 | 0.197 / 0.166 / 0.051 | 0.166 / 0.137 / 0.080 |
| 4 | 0.443 / 0.221 / 0.159 | 0.444 / 0.194 / 0.034 | 0.437 / 0.174 / 0.058 |

### Two seeds stay standing

Seeds 1 and 4 learn to stand early and never leave that solution in 50 M steps: their linear error stays at about
0.44 m/s, the error of a robot standing still. Seeds 2 and 3 leave it between 12.5 M and 25 M, seed 0 before
12.5 M. So, under this training setting, only 3 of 5 central seeds leave the standing solution. This is about
exploration under this setting, not a limit of the model: the same network reaches Q on the other three seeds.
The training setting is not changed for the split runs (gal §1.3, the same training settings for both forms).

### The other options proposed

| option | bounds (lin / yaw / fall) | share of max command | steps to Q, seeds 0 / 2 / 3 (M) | seeds reaching |
|---|---|---|---|---|
| **A (chosen)** | 0.25 / 0.20 / 0.10 | 25 % / 40 % | 9.1 / 20.3 / 21.9 | 3 of 5 |
| B | 0.20 / 0.18 / 0.10 | 20 % / 36 % | 17.3 / 24.0 / 26.7 | 3 of 5 |
| C | 0.30 / 0.22 / 0.20 | 30 % / 44 % | 9.0 / 17.2 / 17.8 | 3 of 5 |

### The final policies without exploration noise

`python -m gauss.evaluate <run>/last.pt` (mean action, gauss's 8 fixed commands scaled to Go2's ranges, 10 s each,
evaluation seed 0):

| seed | linear error (m/s) | yaw error (rad/s) | falls per minute | measured forward speed at 0.5 / 1.0 / −0.4 m/s commanded |
|---|---|---|---|---|
| 0 | 0.106 | 0.046 | 0 | 0.50 / 0.90 / −0.02 |
| 1 | 0.408 | 0.069 | 0 | 0.01 / −0.00 / −0.02 |
| 2 | 0.122 | 0.053 | 0 | 0.49 / 0.98 / −0.00 |
| 3 | 0.134 | 0.041 | 0 | 0.50 / 0.95 / −0.03 |
| 4 | 0.411 | 0.078 | 0 | −0.00 / 0.02 / −0.01 |

What the evaluation shows beyond Q, stated as limits of the baseline:

- **No seed walks backwards.** Under the −0.4 m/s command every policy stays in place. The training commands
  include backward speeds (−0.5 to 0 m/s), but Q does not require tracking them.
- **The gaits are not a regular trot.** On the forward commands of the walking seeds, most touchdowns come from one
  or two feet (for example seed 0 at 1.0 m/s: 33, 2, 2 and 1 touchdowns over 10 s), and the body is low (0.13–0.18 m;
  Go2's hip height is 0.244 m). The reward is the same as at erg's size (velocity tracking, smoothness and
  effort penalties, and a feet-air-time term); it has no term for foot order or base height, and Q measures
  velocity tracking and falls only.
- The yaw error is low for every seed, including the standing ones, because only one of the 8 commands turns.

These points do not change Q. They are reported so that the split form's results are read against what the
central form actually does.

## What comes next

The width search of the split form (neighbours only), as written in
[the stage-2 design](../design/2026-12-13-go2-stage2.md), section 5: two hidden layers of equal width, 16 first, then
32, 48, 64, 128, 256 while a width misses Q; 5 seeds per width, the same budget (50 M), sensors, runner and training
setting. Then the central form at as many widths as the split form needed (equal width trials). First spec:
`sweeps/go2-split-16.json`.
