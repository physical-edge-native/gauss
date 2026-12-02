# Dynamic similarity across gauss's quadrupeds: what "one task across sizes" holds equal

- Date: 2026-11-30
- Issue: #25 (erg-size quadruped), with #52 and #53 (task scaled to each robot's command range)
- Written by an AI assistant (Claude Code) in a scheduled night run. The numbers below were computed from the
  models as gauss loads them (erg at the pinned commit `7c2f070`, Go2 and A2 at the commits in
  `gauss/models.lock.json`), MuJoCo 4.0.1.

## Question

#52 and #53 make the walking task the same on every quadruped "in dimensionless terms": the small-command threshold,
the evaluation commands and the tracking widths are scaled by each robot's **command range**. The size series
(erg's size → Go2 → A2) is meant to differ only in the robot (E1, T3 in the scope record).

Scaling by command range keeps the *reward* comparable. It does not keep the *motion* comparable unless the
command ranges themselves are dynamically similar. This note checks that with the usual measure for legged
locomotion across sizes.

## Background: the Froude number

Alexander and Jayes (1983, "A dynamic similarity hypothesis for the gaits of quadrupedal mammals", *Journal of
Zoology* 201) proposed that animals of different sizes move in a dynamically similar way when they move at the same
Froude number

    Fr = v² / (g h)

with v the forward speed, g gravity and h the hip height (leg length). Gait changes happen at similar Froude numbers
across a wide range of sizes (walk to trot near Fr ≈ 0.5 in many quadrupeds). The matching time unit is
t₀ = √(h / g): durations such as stance time, swing time and control period are comparable when divided by t₀.

## Numbers for gauss's three quadrupeds

h is the mean height of the thigh joints above the floor in the settled standing pose (`WalkEnv.qpos0`).

| | erg's robot | Go2 | A2 |
|---|---|---|---|
| Mass | 1.20 kg | 15.2 kg | 40.1 kg |
| Hip height h | 0.151 m | 0.244 m | 0.412 m |
| Time unit t₀ = √(h/g) | 0.124 s | 0.158 s | 0.205 s |
| Largest forward command | 0.23 m/s | 1.0 m/s | 1.0 m/s |
| **Froude number at the largest command** | **0.036** | **0.42** | **0.25** |
| Speed at A2's Froude number (0.25) | 0.61 m/s | 0.78 m/s | 1.0 m/s |
| Largest yaw command × t₀ | 0.099 | 0.079 | 0.102 |
| Control period (20 ms) / t₀ | 0.16 | 0.13 | 0.098 |
| Feet-air-time target (0.5 s) / t₀ | 4.0 | 3.2 | 2.4 |

## What this shows

1. **The forward commands are far from dynamically similar.** At its largest command erg's robot walks at a Froude
   number about 7 times lower than A2's and 12 times lower than Go2's. In dimensionless terms erg's task is a slow
   walk, A2's a brisk walk, and Go2's close to the walk–trot transition. Go2 and A2 share the same command range in
   m/s but differ by a factor of 1.7 in Froude number.
2. **Yaw commands are roughly similar** (0.08–0.10 in units of 1/t₀), so the yaw part of the task is comparable.
3. **Two fixed times are not scaled.** The control period (20 ms) is 1.6 times longer in erg's time unit than in
   A2's, and the feet-air-time target (0.5 s) asks erg's robot for a swing about 4 t₀ long, against 2.4 t₀ on A2.
   A long air-time target on a small robot rewards slow, high steps; it may also push against erg's slow command
   range.
4. **Why erg's range is low.** erg's command range comes from erg's own task, which is set for what its hobby servos
   can do. A Froude-matched range (about 0.6 m/s for erg's robot) is likely beyond what erg's actuators can deliver, so
   matching the Froude number on erg's side is probably not possible. Matching on the larger robots' side (lower
   commands for Go2 and A2) is possible but moves them away from legged_gym's settings.

## Consequences for E1 and T3 (the size effects)

- With the task as it is (scaled by command range), a difference across sizes mixes **robot size** with **how
  demanding the commanded motion is** (Froude number 0.04 versus 0.25–0.42). This does not make the series wrong, but
  the report should state it, and should not read a difference between erg's size and A2's as a size effect alone.
- Go2 versus A2 is the cleaner pair for a size effect between larger quadrupeds, but it too differs in Froude number
  (0.42 versus 0.25).

## Options (for later; nothing is changed by this note)

- **(a) Keep the task as decided, and report the Froude number** of every robot's commands next to E1/T3, with the
  caveat above. Costs nothing.
- **(b) Add an evaluation at equal Froude number** on the robots that can reach it: for example, evaluate Go2 and A2
  also at the Froude number of erg's largest command (Fr = 0.036: Go2 0.29 m/s, A2 0.38 m/s). Both lie inside their
  command ranges. This changes only the evaluation, not training.
- **(c) Scale the feet-air-time target with t₀** (0.5 s × t₀ / t₀,A2: 0.30 s for erg's robot, 0.39 s for Go2).
  This is the same kind of rule as #52 and #53, and it changes erg's reward before the first-look run.

My recommendation was (a) now, and asking whether (c) should be done before the first-look run at erg's size,
because it changes erg's reward and nothing has been trained at erg's size yet.

**Answered (2026-12-01, coordinator, on #25):** (a) and (c) are both adopted. Each robot's Froude number is reported
next to E1/T3, and the feet-air-time target scales with t₀ (#55). (b) was not decided.

## References

- R. McN. Alexander and A. S. Jayes, "A dynamic similarity hypothesis for the gaits of quadrupedal mammals",
  *Journal of Zoology*, 201(1), 135–152, 1983. doi:10.1111/j.1469-7998.1983.tb04266.x (page range checked against
  the publisher's record on 2026-11-30).
- N. Rudin, D. Hoeller, P. Reist and M. Hutter, "Learning to walk in minutes using massively parallel deep
  reinforcement learning", CoRL 2022 (legged_gym: the origin of the 0.5 s air-time target and the 0.25 tracking
  width).
