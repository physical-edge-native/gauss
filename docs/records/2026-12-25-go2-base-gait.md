# Stage 2b at Go2's size: both forms with the base gait (2026-12-25)

Written by an AI assistant (Claude Code) in a scheduled night run. Part of #95. The set-up, pass condition and
stop rule are those of [the stage 2b design](../design/2026-12-24-go2-base-gait.md). It follows
[stage 2, the width search](2026-12-23-go2-width-search.md).

## Summary

- **Central form, 256-128-64, with the base gait: Q reached in 5 of 5 seeds.** Without the base gait (stage 2), the
  same width reached Q in 3 of 5.
- **Split form, 64-64 per leg, with the base gait: Q reached in 0 of 3 seeds.** All three seeds ended with a linear
  error of 0.43–0.46 m/s and a forward speed of about 0.02 m/s when the command was at least 0.5 m/s: they stepped
  but did not walk forward.
- After 3 misses, the split form cannot reach 3 of 5, so it misses Q. Under the stop rule (design, section 5), the
  study stops there. Seeds 3 and 4 of the split form were not run (deviation 1 below).
- **The hypothesis is not supported** under this one setting: with a base gait that already steps, the split form
  did not leave the standing solution.
- The "differ" rule needs 5 seeds per set-up. The split form has 3, so no comparison under that rule is made here.
  The tables report every seed that ran.
- **This is a result against the split form, PENA's approach, and is reported with the same weight as a result for
  it would be.** Split did not reach Q in 3 of 3 seeds, and the study stopped by its rule. Central reached Q in 5 of
  5. Seeds 3 and 4 of the split form will not be run (coordinator's decision, level 1, 2026-12-25).
- All of this holds under one training setting and one base gait, scaled from erg's and not tuned for Go2. It is not
  a finding about the split form in general.

## Set-up

As in the design, section 2. In short:

- Robot Go2 (MuJoCo Menagerie at the commit pinned in `gauss/models.py`), the base gait (`--base-gait`, trot in
  place, period 0.572 s, step height 0.0194 m), foot contact on, entropy coefficient 0, every action std bounded at
  1.0, 512 environments × 24 steps per update, 4 workers and 4 threads, 50,012,160 environment steps (4,070 updates)
  per seed. The critic is 256-128-64 in both forms.
- Specs: `sweeps/go2-central-gait.json` (hidden 256-128-64) and `sweeps/go2-split-64-gait.json` (hidden 64-64 per
  leg, 4 controllers with the same weights, neighbours only).
- Every run's `config.json` names gauss `77cc105`. Runs went in chunks of 85 minutes with
  `scripts/stage1-chunk.sh`, resuming from `last.pt`.
- Results: the `stage1-runs` branch, at commit `78257fd`. Each run's directory has `config.json`, `log.jsonl` and
  `done.json`.
- Q checked with
  `python -m gauss.quality <dir> --max lin_vel_err=0.25 --max yaw_rate_err=0.20 --max fall_rate=0.10 --hold 20`.
- Machine: Linux x86_64 cloud container, 4 threads, CPU only.

## Central form, 256-128-64, with the base gait

| seed | reaches Q | steps to Q (M) | CPU h to Q | at the end: linear error (m/s) | yaw error (rad/s) | fall rate | forward speed when commanded ≥ 0.5 m/s | CPU h, whole run |
|---|---|---|---|---|---|---|---|---|
| 0 | yes | 49.5 | 14.21 | 0.123 | 0.100 | 0.000 | 0.675 | 14.3 |
| 1 | yes | 13.2 | 3.61 | 0.097 | 0.099 | 0.125 | 0.738 | 12.5 |
| 2 | yes | 6.5 | 1.78 | 0.090 | 0.091 | 0.000 | 0.725 | 13.3 |
| 3 | yes | 20.6 | 5.78 | 0.111 | 0.090 | 0.000 | 0.701 | 12.9 |
| 4 | yes | 10.7 | 2.73 | 0.083 | 0.086 | 0.091 | 0.699 | 12.8 |

Steps to Q: mean 20.1 M (sd 17.2 M). CPU h to Q: mean 5.62 (sd 5.02). Seed 0 reached Q near the end of its budget.
The end values are of the last update only. Fall rates above 0.10 there come from single updates with few episodes
ending; Q is a hold over 20 updates.

## Split form, 64-64 per leg, with the base gait

| seed | reaches Q | lowest linear error, mean over 20 updates (m/s) | at the end: linear error (m/s) | yaw error (rad/s) | fall rate | forward speed when commanded ≥ 0.5 m/s | CPU h, whole run |
|---|---|---|---|---|---|---|---|
| 0 | no | 0.408 | 0.465 | 0.267 | 0.167 | 0.017 | 15.8 |
| 1 | no | 0.417 | 0.461 | 0.252 | 0.000 | 0.019 | 16.0 |
| 2 | no | 0.409 | 0.425 | 0.264 | 0.000 | 0.019 | 16.1 |
| 3 | not run | | | | | | |
| 4 | not run | | | | | | |

No split seed came near the linear limit of 0.25 m/s at any point. A robot standing still has about 0.44 m/s on
these commands (stage 2 record).

## Deviations from the design

1. **Split seeds 3 and 4 were not run.** After seeds 0–2 missed Q, at most 2 of 5 seeds could reach it, so the
   split form misses Q whatever seeds 3 and 4 do. The design says the study stops when split 64 misses Q. Running
   them would cost about 32 CPU h. They would be needed only for a comparison under the "differ" rule. The night
   agent stopped (level 0, the same reading of the stop rule as in stage 2), and the coordinator confirmed on
   2026-12-25 (level 1) that they will not be run.

## Limits

- One setting per form. No width search with the base gait.
- The base gait was scaled from erg's by the hip height, not tuned for Go2. A different period or step height might
  change the result. It steps in place, so forward motion still has to be learned.
- With the base gait, the task differs from stage 2's (gauss's own task has no base gait, #25).
- The same limits as in stage 2 apply (stage-2 design, section 8).

## What follows

- As decided on #76 (comment 8003117665), #76 can be closed with this record, and work at A2's size starts.
