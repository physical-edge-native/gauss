# Stage 3 at A2's size: the final policies without exploration noise, and the training curves (2026-12-26)

Written by an AI assistant (Claude Code) in a scheduled night run. Part of #100. It follows
[the stage 3 record](2026-12-26-a2-stage3.md) and carries out step 1 of the coordinator's decision on #100
(comment 8081957689): evaluate the saved policies without exploration noise and report the numbers next to the
noisy ones. **Nothing here changes a pass condition or the stage 3 result** (central 5 of 5, split 64-64 0 of 3).

## Summary

- **The split policies stand still without noise.** The final split 64-64 policies have a linear error of
  0.41 m/s on the fixed commands and move forward at 0.00–0.01 m/s when 0.5 or 1.0 m/s is commanded. They do not
  fall. Their near-misses in training (lowest 20-update linear error 0.259–0.265 m/s) were not held back by noise.
- **Those near-misses came early, while the robot was falling.** Each split seed had its lowest linear error at
  updates 111–179, when about 85 % of episodes ended in a fall. By update 400–800 every seed had moved to standing:
  fewer falls and a linear error near the standing value. Q also requires a fall rate of at most 0.10, so the
  near-misses were not close to Q.
- **The central policies walk without noise.** Linear error 0.04–0.09 m/s, and measured forward speed 0.46–0.53 m/s
  at 0.5 m/s commanded and 0.94–1.01 m/s at 1.0 m/s commanded.
- **Cause: not explained.** Neither the evaluation nor the curves point to one specific cause of the split form's
  move to standing. As the coordinator's decision (step 2) asks, no design for a changed split training is written.

## How the evaluation was made

- `python -m gauss.evaluate <run>/last.pt --seed 0` on the final checkpoint (update 4,070) of every run in the stage 3
  record. This is the same tool and evaluation seed as in [the Go2 central record](2026-12-14-go2-central-and-q.md).
- The policy's mean action is used, with no exploration noise. The environment adds no observation noise; only the
  starting pose is randomised, from evaluation seed 0. Messages between the split controllers are passed every
  control step with no loss and no extra delay.
- gauss's 8 fixed commands, each run for 10 s from standing, with tracking error measured after the first second.
  The commands are forward 0, 0.3, 0.5, 0.8, 1.0 and −0.4 m/s, sideways 0.3 m/s, and turning 0.5 rad/s.
- **These numbers are not the same quantity as the training metrics.** Training averages over randomly drawn
  commands, with noise. The evaluation averages over the 8 fixed commands, without noise. The two are reported side
  by side, not compared against Q.
- Run at gauss `fec1c5a`, on the checkpoints on the `stage1-runs` branch at `083caaa`.

## Central form, 256-128-64

| seed | training, end: linear error (m/s) | no noise: linear error (m/s) | no noise: yaw error (rad/s) | no noise: falls per minute | measured forward speed at 0.5 / 1.0 / −0.4 m/s commanded | touchdowns per foot at 1.0 m/s, 10 s | base height at 1.0 m/s (m) |
|---|---|---|---|---|---|---|---|
| 0 | 0.092 | 0.093 | 0.026 | 0 | 0.52 / 1.01 / −0.39 | 18, 18, 18, 18 | 0.46 |
| 1 | 0.093 | 0.059 | 0.077 | 1.5 | 0.53 / 0.94 / −0.36 | 33, 21, 21, 21 | 0.24 |
| 2 | 0.083 | 0.092 | 0.030 | 0 | 0.48 / 0.98 / −0.02 | 16, 16, 17, 18 | 0.27 |
| 3 | 0.091 | 0.055 | 0.031 | 0 | 0.52 / 0.97 / −0.39 | 21, 20, 22, 21 | 0.46 |
| 4 | 0.084 | 0.044 | 0.040 | 0 | 0.46 / 0.95 / −0.39 | 33, 23, 23, 23 | 0.25 |

- Seed 1's 1.5 falls per minute are 2 falls in 80 s, one under the standing command and one under the turning
  command.
- Seed 2 does not walk backwards: it stays in place under −0.4 m/s. The other four track that command.
- At 1.0 m/s, seeds 0 and 3 keep the body at about 0.46 m and step with all four feet about equally often. Seeds 1, 2
  and 4 carry the body low (0.24–0.27 m), and in seeds 1 and 4 one foot touches down more often than the others. The
  reward has no term for base height or foot order, and Q does not measure them (as at Go2's size).

## Split form, 64-64 per leg

| seed | training, end: linear error (m/s) | no noise: linear error (m/s) | no noise: yaw error (rad/s) | no noise: falls per minute | measured forward speed at 0.5 / 1.0 / −0.4 m/s commanded | touchdowns per foot at 1.0 m/s, 10 s | base height at 1.0 m/s (m) |
|---|---|---|---|---|---|---|---|
| 0 | 0.441 | 0.407 | 0.078 | 0 | 0.01 / 0.01 / −0.00 | 2, 1, 1, 4 | 0.26 |
| 1 | 0.450 | 0.413 | 0.073 | 0 | 0.00 / −0.02 / 0.00 | 2, 2, 2, 3 | 0.25 |
| 2 | 0.430 | 0.410 | 0.072 | 0 | 0.01 / 0.00 / 0.00 | 2, 2, 2, 5 | 0.37 |
| 3 | not run | | | | | | |
| 4 | not run | | | | | | |

The split policies barely step (1–5 touchdowns per foot in 10 s) and do not move. Their yaw error is low because
only one of the 8 commands turns.

## The training curves

Means over 20 updates starting at the update shown. Noise std is that of the joint actions.

| run | update | linear error (m/s) | yaw error (rad/s) | fall rate | forward speed when commanded ≥ 0.5 m/s | joint noise std |
|---|---|---|---|---|---|---|
| central s0 | 100 | 0.244 | 0.254 | 0.556 | 0.559 | 0.53 |
| central s0 | 200 | 0.177 | 0.173 | 0.078 | 0.667 | 0.37 |
| central s0 | 400 | 0.141 | 0.120 | 0.048 | 0.710 | 0.25 |
| split s0 | 100 | 0.271 | 0.469 | 0.849 | 0.508 | 0.50 |
| split s0 | 200 | 0.270 | 0.379 | 0.865 | 0.472 | 0.35 |
| split s0 | 400 | 0.411 | 0.317 | 0.485 | 0.080 | 0.24 |
| split s0 | 800 | 0.412 | 0.280 | 0.064 | 0.053 | |
| split s1 | 100 | 0.276 | 0.483 | 0.867 | 0.482 | |
| split s1 | 400 | 0.432 | 0.321 | 0.069 | 0.043 | |
| split s2 | 100 | 0.266 | 0.470 | 0.866 | 0.546 | |
| split s2 | 800 | 0.428 | 0.278 | 0.249 | 0.053 | |

Lowest 20-update mean linear error of the split seeds: 0.259 at update 179 (s0), 0.265 at update 131 (s1) and 0.261
at update 111 (s2). The joint noise std of split s1 and s2 follows that of s0 closely (within 0.02 at these updates).

What the curves show:

- Both forms start the same way: by update 100 they move forward at about 0.5 m/s when commanded and fall in most
  episodes.
- The central form then learns not to fall while keeping its forward speed. By update 200 its fall rate is 0.08 and
  its forward speed 0.67 m/s.
- The split form keeps falling in about 85 % of episodes until update 200. Its fall rate then drops only as its
  forward speed drops, to standing. It does not leave standing in the remaining 3,600 or more updates.
- The joint-action noise std is the same in both forms at every update shown (it starts at 1.0 in both). The `std`
  field in the split logs is lower only because it also averages the message std, which starts at 0.1. So a
  different exploration noise on the joints does not explain the difference.

## Why the cause is recorded as "not explained"

The curves show *what* happens: the split form does not learn to stay up while moving forward, and it settles on
standing. They do not show *why*. Several differences between the forms could each produce this, and these runs do
not separate them:

- what each controller sees (its own leg and its neighbours' messages, against the whole body);
- the policy's size (6,983 parameters per controller, shared across 4 legs, against 57,804);
- shared weights across legs, and messages that must be learned at the same time as the gait;
- the training setting, chosen at Go2's size for the central form.

Picking one of these for a new study would be a guess, not something the data point to. So, following step 2 of the
coordinator's decision, no new design is written. The coordinator or the maintainer may still choose a study on
other grounds.

## Limits

- One evaluation seed and 8 fixed commands of 10 s each per policy. Short and few; good enough to tell walking from
  standing, not to rank the central seeds.
- Only the final checkpoints were saved. The split policies of updates 100–200 cannot be evaluated without noise.
- The limits of the stage 3 record apply.
