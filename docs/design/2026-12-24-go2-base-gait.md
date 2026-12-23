# Stage 2b at Go2's size: both forms with the base gait (2026-12-24)

Written by an AI assistant (Claude Code) in a scheduled night run, for #95. The coordinator decided on this
follow-up on #76 (option (b), comment 8003117665, 2026-12-23). The decision was made under pena-meta
`decisions/2026-12-13-coordinator-decides-except-spending.md`, and the maintainer can overrule it there. The rules
are those of [the stage-2 design](2026-12-13-go2-stage2.md) unless this note says otherwise.

## 1. Why

In stage 2 ([record](../records/2026-12-23-go2-width-search.md)), the split form reached Q at none of 6 widths
(0 of 30 seeds). The central form reached Q only at 256-128-64 (3 of 5). Almost every seed that missed Q, in both
forms, ended with a linear error of about 0.44 m/s, the error of a robot standing still.

**Hypothesis:** at Go2's size, what blocks the split form is that its policies stay standing, not the size of its
network. With a base gait that already steps, the split form leaves the standing solution and reaches Q.

The same follow-up was made at erg's size in the control effect study
([record](../records/2026-12-13-effect-study-control-results.md)). There, with the base gait, the split form walked
but did not hold Q.

## 2. Set-up

| | central | split |
|---|---|---|
| spec | `sweeps/go2-central-gait.json` | `sweeps/go2-split-64-gait.json` |
| hidden | 256-128-64 | 64-64 per leg |
| layers of one controller (with the gait's clock) | 63-256-128-64-12 | 38-64-64-7 |
| parameters (distinct) | 58,316 | 7,111 |
| multiply-adds per control step, robot | 57,856 | 27,904 |
| base gait, per robot and step | 24 transcendental functions, 32 multiplications | the same |
| seeds | 0–4 | 0–4 |

- **The same for both forms:** robot Go2, the base gait, foot contact on, entropy coefficient 0, every action std
  bounded at 1.0, 512 environments × 24 steps per update, 4 workers and 4 threads, 50,012,160 environment steps
  (4,070 updates) per seed. The critic and the runner (`scripts/stage1-chunk.sh`) are also the same.
- **Why these two settings:** 256-128-64 is the only central width that reached Q in stage 2. 64-64 is the split
  width used in the erg-size effect study, so the two studies can be read side by side.
- **Order:** central first, then split. Each run goes in chunks of 85 minutes.

## 3. The base gait at Go2's size (a classical part, gal §1.6)

`gauss.gait` had erg's base gait only (erg 7c2f070, used in #66). For #95 it gets the same pattern for Go2:

- **The pattern is unchanged.** It is a trot stepping in place: diagonal legs move together, half a period apart.
  Each foot is on the ground for the first half of its cycle. In the second half it rises along a half-sine arc
  and comes down at the same place. Abduction stays at zero.
- **Leg model:** Go2's thigh and calf are both 0.213 m (MuJoCo Menagerie at the commit pinned in
  `gauss/models.py`). The foot sphere's centre is also 2 mm behind the calf's axis; the two-link model leaves this
  out.
- **The standing point** comes from gauss's Go2 standing pose (hip 0.9 rad, knee −1.8 rad). The two-link model
  puts the foot 0.265 m under the hip flexion shaft, directly below it. The gait's standing angles equal the pose to
  rounding (tested).
- **Scaled from erg by the hip height:** 0.244 m for Go2 against 0.151 m for erg (a ratio of 1.616).
  - The step height scales with the length: 0.012 m × 1.616 = 0.0194 m.
  - The period scales with the square root of the length, so the Froude number is the same and the gait is
    dynamically similar: 0.45 s × √1.616 = 0.572 s.
  - This is the night agent's choice (level 0). It was not tuned.
- **What the policies see:** the gait's clock, (sin, cos) of 2π t / 0.572 s, as at erg's size.
- **A check before any run:** with zero action, the robot keeps its feet under it for 10 s in both settings (no
  fall). With the gait, its mean height is 0.233 m; without it, 0.240 m.

The task at Go2's size is now different from stage 2's (gauss's own task has no base gait, #25). The record will
say so.

## 4. Pass condition and how results are read

- **Q is unchanged:** `lin_vel_err` ≤ 0.25 m/s, `yaw_rate_err` ≤ 0.20 rad/s and `fall_rate` ≤ 0.10, held for 20
  updates. A set-up reaches Q when at least 3 of its 5 seeds do.
- **The "differ" rule is unchanged** (stage-2 design, section 6): 5 seeds per set-up and per-seed ranges that do
  not overlap. Otherwise the result is "no difference shown".
- **What the hypothesis predicts:** the split form reaches Q (at least 3 of 5). If it does not, the hypothesis is
  not supported, and that is the result.
- Every seed is reported. Seeds are not dropped and not run again.

## 5. Stop rule and deadline

- There is one setting per form and no width search. If split 64 misses Q, the study stops there.
- **Deadline 2027-01-24.** If the runs cannot all finish by then, they stop, and the record says what ran.
- Results go in a record in `docs/records/` as they come, whichever way they fall. Then #76 is closed and A2's size
  starts.

## 6. Limits

- The base gait was scaled, not tuned for Go2. A different period or step height might change the result.
- It steps in place (stride 0). Forward motion still has to be learned.
- The same limits as in stage 2 apply (stage-2 design, section 8).
