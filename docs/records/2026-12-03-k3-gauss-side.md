# K3, gauss's side: central policy at erg's size on erg-style commands (2026-12-03)

Written by an AI assistant (Claude Code) in a scheduled night run. Part of #25. The check is defined in
`docs/design/2026-11-27-expected-differences.md`, "Check against erg at erg's size (stage 1)", row K3. This run follows
the coordinator's answer of 2026-12-03 on #25 (option (a)).

**Status: K3 against erg is pending.** erg has no central result evaluated this way yet, so this record holds gauss's
side only. It is neither a pass nor a fail against erg.

## Setup

- Policies: gauss's central policy at erg's size, seeds 0–4, the final checkpoints (`last.pt`, 20,004,864 environment
  steps each) on the `stage1-runs` branch, trained at gauss `81fcedf`.
- Robot model: erg's `models/quadruped.xml` at erg `7c2f070`, fetched and checked by SHA-256 (`gauss/models.py`).
- Commands: 100, drawn as `erg.env.draw_command` draws them (uniform in ±`COMMAND_MAX` = ±0.23 m/s, ±0.12 m/s,
  ±0.8 rad/s), on numpy's default generator with seed 0. The same 100 commands for every policy.
- Each command: start from standing, 10 s (`REACH_SECONDS`) with the mean action. The mean velocity over the 10 s
  (forward and sideways in the body frame, yaw rate) is compared with the command.
- **Reading of "within 20 %"** (gauss's provisional reading, not erg's pass condition): no fall, and each component
  within 20 % of the command or 20 % of `COMMAND_MAX`, whichever is larger. No component of a command exceeds
  `COMMAND_MAX`, so this is a **fixed tolerance per component: 0.046 m/s forward, 0.024 m/s sideways, 0.16 rad/s
  turning.**
- Script: `scripts/k3_gauss_side.py`. Machine: Linux x86_64 cloud container, 4 threads, Python 3.13, MuJoCo 4.0.1,
  numpy 2.5. About 2 minutes in all.

## Result

Both readings side by side, as the coordinator asked on #25, until erg answers (physical-edge-native/erg#163).
**Neither is a pass or fail against erg.**

| seed | share reached, provisional reading (fixed tolerance) | share reached, relative reading | falls | misses under the provisional reading |
|---|---|---|---|---|
| 0 | 1.00 | 0.80 | 0 | – |
| 1 | 1.00 | 0.95 | 0 | – |
| 2 | 0.99 | 0.89 | 1 | command (−0.21, 0.06, 0.18): fell |
| 3 | 1.00 | 0.83 | 0 | – |
| 4 | 0.99 | 0.92 | 0 | command (0.00, 0.01, 0.46): turned at 0.19 rad/s |
| **mean (std over seeds)** | **0.996 (0.005)** | **0.878 (0.062)** | | |

- **Relative reading:** each component within 20 % of the commanded value, with a floor of 5 % of `COMMAND_MAX`
  (0.0115 m/s, 0.006 m/s, 0.04 rad/s), and no fall.
- The provisional reading is loose: it allows 0.16 rad/s of turning error even on a small turn command. Most misses
  under the relative reading are in turning, where the training curves were also still falling (the comment on #25
  that proposes Q).
- The per-command means and both verdicts are in `2026-12-03-k3-gauss-side.json`, so K3 can be re-computed under erg's
  reading without rerunning.
- Running the script a second time gave bit-identical per-command means on the same machine.
