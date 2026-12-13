# Stage 1 at erg's size: the split form does not learn a gait from scratch (2026-12-11)

> **erg commit** (added 2026-12-13, #74): The runs here were measured on erg's model at erg `7c2f070`. On 2026-12-13
> gauss moved to erg `a8655b5` (heavier body, two more collision boxes; total mass 1.199 to 1.326 kg). They were not re-run.
> See [the check against erg at `a8655b5`](2026-12-13-check-against-erg.md).

Written by an AI assistant (Claude Code) in a scheduled night run. Part of #25. This record follows the
maintainer's decision of 2026-12-11 on #25 (options 1 and 2): keep the task (one task on every robot, no gait
clock), record this result, stop the width search, and run the gait-clock diagnostic once.

## Result

On erg's robot (erg's model at `7c2f070`), with gauss's task and Q at erg's size
([Q record](2026-12-04-erg-central-and-q.md)):

- **Central form:** 5 of 5 seeds reach Q, after 11.3 M environment steps on average.
- **Split form (neighbours-only, one controller per leg):** **0 of 5 seeds reach Q** at width 16 × 16 (3 seeds run)
  and at width 32 × 32 (2 seeds run), each over the full budget of 20 M steps. Every seed settles at the error of a
  robot that stands still by about update 200 and stays there.

| run | env steps | CPU h | linear error (m/s) | yaw error (rad/s) | fall rate |
|---|---|---|---|---|---|
| split 16 × 16, seed 0 | 20.0 M | 3.6 | 0.146 | 0.487 | 0.222 |
| split 16 × 16, seed 1 | 20.0 M | 2.2 | 0.145 | 0.458 | 0.125 |
| split 16 × 16, seed 2 | 20.0 M | 3.5 | 0.139 | 0.419 | 0.167 |
| split 32 × 32, seed 0 | 20.0 M | 3.2 | 0.140 | 0.524 | 0.154 |
| split 32 × 32, seed 1 | 20.0 M | 3.2 | 0.152 | 0.580 | 0.350 |
| Q bound | | | ≤ 0.035 | ≤ 0.22 | ≤ 0.05 |

Values are the training metrics at the last update. With erg's commands, a robot that stands still has a mean
linear error of about 0.138 m/s and a mean yaw-rate error of about 0.40 rad/s.

- Store: `stage1-runs`, commits `d22db8b` (width 16) and `4edf027` (width 32); training code gauss `b18b9b0` and
  `b423ccb`.
- **The width search stops here.** Width 16 is settled (3 of 5 seeds missed Q). Width 32 has 2 of 5 seeds; its
  remaining seeds and the wider widths (48 to 256) are not run, by the maintainer's decision. So G1-R at erg's size
  has no split-form steps or computation to Q, only "did not reach Q within the budget".

## Diagnostics (not results)

Each was 300 updates at width 32, seed 0, one change at a time, against the first 300 updates of the width-32 seed-0
run. Details in #25 (comment 7425595973) and the specs `sweeps/diag-split-1.json` to `diag-split-5.json`.

| change | outcome at updates 273–300 (linear error, m/s) |
|---|---|
| none (reference) | 0.141 |
| entropy bonus 0 | 0.138; the late growth of the action noise and the falls disappear |
| fixed learning rate 3e-4 | 0.152 (slower to the same point) |
| initial joint noise 0.5 | 0.135 |
| messages in the same step | 0.141 |
| `feet_air_time` weight 0 | 0.139 |
| command scaled × 4 in the observation | 0.141 |
| shared gait clock (period 0.45 s) | 0.143; no change (store commit `b35ff38`, training code gauss `cb667db`) |

Checked without a run: the learned message values are outside the entropy bonus, and both forms use the same
critic (the same 61-value whole-body observation, 256-128-64).

**The shared gait clock does not free the split form either.** With the clock as an extra input to every leg and to
the critic, the run follows the reference curve (0.144 at updates 200–228, 0.143 at 273–300) and its linear tracking
reward stays at 0.0064 per step. So missing shared timing alone is not the limit; erg's experience suggests the base
gait itself, not the clock, is what lets its forms walk.

The split form earns about a third of the central form's linear tracking reward per step from update 300 on, and that
does not change with training. erg met the same standing-still optimum in both of its forms whenever a gait had to be
found from scratch; its forms walk only with a base gait (erg pilot 5). The research note
[gait from scratch and split control](../research/2026-12-05-gait-from-scratch-and-split-control.md) relates this to
published work.

## Limits

- Five seeds in all, at two widths. A larger budget or a wider controller was not tried beyond width 32; the curves
  are flat from about update 200 to 1628, so neither looks likely to change the outcome, but this is not measured.
- Training metrics include exploration noise; no separate evaluation of the split runs was made, since none reached Q.
- This holds for erg's small robot and its commands (Froude number about 0.036). Whether the split form learns a gait at
  A2 and Go2 sizes is open.
