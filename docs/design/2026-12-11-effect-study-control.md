# Effect study (control): per-leg split against one whole-body policy on erg's MuJoCo model — design

Date: 2026-12-11, updated 2026-12-12. Issue: #66. Status: **decided** (the maintainer's answers of 2026-12-12 on #66,
relayed by the coordinator: comments 7640661379, 7641534814 and 7641578496). Written by an AI assistant (Claude Code) in a scheduled night run.

This record fixes the hypotheses, the measures and the pass conditions **before** any new measurement. It carries out
items 1, 2 and 5 of pena-meta `decisions/2026-12-11-effect-studies-first-comparisons.md` for gauss. It follows the
shared definitions in gal PR #18 (`docs/design/2026-12-11-effect-study-definitions.md`). The maintainer decided
gal#18's open questions on 2026-12-12 (rule for "differ", equal budget, how delay is stated). This record takes those
decisions as the coordinator relayed them (gal#18 comments 7641346266 and 7641512607). This session could not read
those comments itself; the maintainer's review of this record is the check. It refers to their sections by number: §1 fairness, §2 measures, §3 pass conditions, §4 reporting, §5 limits. When gal's
definitions land, this record is aligned to the merged text in a follow-up pull request, and the differences are listed
there.

Nothing here changes the [scope record](2026-11-27-scope-and-comparison.md). This record names, for one robot, which of
the scope's measures M1–M5 are reported under which shared measure. It also states what can and cannot be claimed after
the result of #25.

## What is compared

| | Whole-body (central) | Per-leg split (neighbours only) |
|---|---|---|
| Controllers | 1 | 4, one per leg; weights shared |
| Inputs | the whole-body observation (61 values; 63 with the base gait's clock) | the leg's own joints and contact, the body's IMU and command, and messages from its two neighbouring legs (36 values; 38 with the base gait's clock) |
| Outputs | 12 joint targets | 3 joint targets and 4 learned message values per leg |
| Messages | none | each leg sends 5 values (foot contact and 4 learned values) to each of its 2 neighbours, one control step late |
| Critic (training only) | 61 → 256-128-64 → 1 (63 inputs with the base gait's clock) | the same |
| Training | PPO, gauss's task and rewards, 20 M environment steps | the same |

- **Robot:** erg's quadruped: erg's MuJoCo model `models/quadruped.xml` at erg commit `7c2f070` (2026-11-29, the
  merge of erg#67, body layout L1). The file is checked by SHA-256 (`gauss/models.py`, `gauss/models.lock.json`).
  - **Why this commit:**
    - erg does not version its model separately. gauss therefore pins one erg commit, by pena-meta decision
      `2026-11-28-gauss-uses-ergs-model.md`, which asked for a commit after erg#67.
    - Everything this study builds on was run at this commit: the central form, Q at erg's size (2026-12-04) and the
      split runs of #25.
    - The checks against erg (K1 bit-identical stepping, K2 standing; `docs/design/2026-11-27-expected-differences.md`)
      are also at this commit.
    - Changing the model mid-study would make Q and the #25 result not comparable with new runs.
  - **erg has moved on:** erg's main is now `adcb170`, with 15 commits since `7c2f070` that touch `models/`. Among them
    are mass changes (mass target 1.33 kg without a head, erg#136), and erg PR #178 adds +5.5 g. So the model gauss
    uses is older than erg's present robot.
  - **Moving the pin:** this is its own issue and pull request in gauss, with the standing and determinism tests
    passing (decision of 2026-11-28, item 3). Q at erg's size would then be set again from the central form. Whether
    and when to move it is not part of this study. Every result names the erg commit it used.
- **Sensors (§1.2):** the same body sensors for both forms: joint positions and velocities, IMU, foot contact, and the
  command. **No camera** (gauss's own condition, consistent with pena-meta PR #60). The split form sees a subset of the
  central form's inputs, plus the messages.
- **Hardware:** none, in simulation only (MuJoCo 4.0.1, CPU). No GPU is used.

## What is already known (#25)

Record: `docs/records/2026-12-11-erg-split-no-gait.md` (PR #65).

- **Central form:** 5 of 5 seeds reach Q, after 11.3 M environment steps on average.
- **Split form:** 0 of 5 seeds reach Q within 20 M steps, at width 16 (3 seeds) and width 32 (2 seeds). Every seed
  settles at the error of a robot that stands still.
- Seven one-change diagnostics did not free it, the shared gait clock among them.

So, with gauss's task (no base gait) at erg's size:

- Every measure that needs a split policy *at Q* is undefined: computation of the smallest network at Q, and R.
- T is "did not reach Q within the budget" (§3.4).
- Measures that are counted from shapes and the data flow (C, D, L) are defined for any network size. They are
  reported, but **they say nothing in favour of a form that does not reach Q**. They are reported as counts at the
  widths that were trained, beside the quality each one reached.

## Measures used (§2)

| Shared measure | gauss's measure | At erg's size, now |
|---|---|---|
| Q | `gauss.quality` bound (linear error ≤ 0.035 m/s, yaw-rate error ≤ 0.22 rad/s, fall rate ≤ 0.05, held 20 updates) | central 5/5; split 0/5 |
| C | M1: inference computation (multiply-adds per control step) and memory (parameters, and the largest set of values alive at once), each given as **total / central part / largest edge device**. The central policy fills total and central part; the per-leg form fills total and largest leg (one leg's controller). Counted by `gauss.train.computation` and cross-checked exactly by PyTorch's FLOP counter (`tests/test_computation.py`, §3.2) | counted below |
| D | messages between legs, in values and bytes per step at a stated encoding; the central form sends none between controllers. Sensor data to the one computer is reported for both forms | counted below |
| L | delay of one step, stated **in control steps** (1 step = 20 ms at 50 Hz): from a sensor reading to the joint target that uses it, including message delay | split: 0 steps for the leg's own sensors, 1 step for a neighbour's (messages arrive one step late); central: 0 steps |
| R | M4: Q under message loss 0–30 %, extra delay 0–2 steps with jitter, one leg's controller stopping and coming back, and one leg's sensors frozen or noisy (both forms) | with the base gait (below) |
| T | M2 and M5: **learning curves** of Q's quantities against environment steps and against training operation counts; read at the equal-data and equal-computation points fixed below, with the rule for "differ" applied at each point; also steps to Q, or the full budget. CPU hours are logged | central 11.3 M steps to Q (mean); split: not reached in 20 M |
| G | the load the central policy would put on one computer, as multiply-adds per second at 50 Hz; no GPU time is claimed | counted from C |
| E | from dyne's ESP32 measurements, applied to C and D, only once those measurements exist; otherwise a limit (§5) | not reported yet |
| P | only with prices the maintainer has agreed to | not reported |
| B | — (perception only) | — |

### Counts at the trained widths (gauss main `10d835f`, `gauss.train.computation`)

| Policy as run on the robot | Controllers | Parameters per controller | Multiply-adds per controller per step | Robot total multiply-adds per step | Message values sent per step (robot) |
|---|---|---|---|---|---|
| central 61 → 256-128-64 → 12 | 1 | 57,804 | 57,344 | 57,344 | 0 |
| split 36 → 16-16 → 7 | 4 | 983 | 944 | 3,776 | 40 |
| split 36 → 32-32 → 7 | 4 | 2,471 | 2,400 | 9,600 | 40 |

- A split controller at either width is within the 8,192-parameter limit of Dyne's `mlp-actor` (full variant); the
  central policy is not.
- This is **not** a result about fitting on microcontrollers: neither split width reaches Q.
- These counts are **without the base gait**, as in #25. The study's runs use the base gait, whose clock adds 2
  inputs to every network (corrected 2026-12-13 after gal's check; the results do not change, because the results
  script reads the sizes from each run's `config.json`). As run in the study (from the runs' `config.json`):

| Policy as run in the study (base gait) | Controllers | Parameters per controller | Multiply-adds per controller per step | Robot total multiply-adds per step | Largest set of values alive at once, per device |
|---|---|---|---|---|---|
| central 63 → 256-128-64 → 12 | 1 | 58,316 | 57,856 | 57,856 | 384 |
| central 63 → 512-256-128 → 12 | 1 | 198,540 | 197,632 | 197,632 | 768 |
| split 38 → 32-32 → 7 | 4 | 2,535 | 2,464 | 9,856 | 70 |
| split 38 → 64-64 → 7 | 4 | 7,111 | 6,976 | 27,904 | 128 |

  The base gait itself (a classical part) adds 6 transcendental functions and 8 multiplications per leg and step.

- The second count for §3.2 is in place: `tests/test_computation.py` (#68) checks the multiply-adds against PyTorch's
  FLOP counter and the parameters against the real networks, exactly, for both forms.

In the shape the shared definitions ask for (inference only; the critic is used in training and is not on the robot):

| Policy | Multiply-adds per step: total / central part / largest edge device | Parameters: total / central part / largest edge device | Largest set of values alive at once, per device |
|---|---|---|---|
| central 256-128-64 | 57,344 / 57,344 / — | 57,804 / 57,804 / — | 384 (layers of 256 and 128) |
| per-leg 16-16 | 3,776 / — / 944 | 3,932 / — / 983 | 52 (input of 36 and layer of 16) |
| per-leg 32-32 | 9,600 / — / 2,400 | 9,884 / — / 2,471 | 68 (input of 36 and layer of 32) |

- Memory is in values. At 4 bytes per value (32-bit floats) it is four times as many bytes. Each leg holds its own copy
  of the shared weights.
- The values alive at once are the input and output of the largest layer. They are counted from the shapes here, and
  the measurement work adds a check of them.

### Points where the learning curves are read (fixed before measuring)

- **Equal data:** 5 M, 10 M and 20 M environment steps.
- **Equal computation:** each form's training operations (multiply-adds of the policy and critic, forward and
  backward, in rollouts and in the PPO updates) are counted per update with PyTorch's FLOP counter. The curves are read
  at the operation counts that the form with the smaller total reaches at 5 M, 10 M and 20 M steps. Both forms are
  read at the same operation counts.
- At each point the value used is the mean over the last 20 updates up to that point, for each seed. The rule for
  "differ" is applied to the per-seed values.

## Hypotheses, fixed before measuring

Each hypothesis has the outcome that would refute it. Weak and strong outcomes are reported alike (§4). None of them
claims that one form is better overall.

**H1 — learning from scratch (T, Q).** With gauss's task (no base gait), the split form does not reach Q within the
budget at erg's size.

- Already observed in #25: 0 of 5 seeds.
- The study reports it as its first result, with every seed.
- Refuted if any later split run on this task and budget reaches Q. That run would be reported, and H1 rewritten.

**H2 — computation per device (C).** Among networks that reach Q, the smallest split controller needs fewer
parameters and multiply-adds *per device* than the central policy, and fits the reference microcontroller's limit.

- Tested with the base gait (below), where the split form is expected to reach Q.
- Refuted if the smallest split controller that reaches Q does not fit. Also refuted if the central policy that reaches
  Q fits as well, since then the split form gives no advantage in computation.

**H3 — total cost (C, D).** The split robot as a whole computes no more than the central policy, but it sends
messages the central form does not.

- Reported beside H2 with the same weight.
- Refuted for computation if the split robot's total multiply-adds exceed the central policy's at Q.

**H4 — faults (R).** Under message loss and extra delay, the split form's Q degrades. The thresholds, fixed by the
maintainer on 2026-12-12, are:

- At 10 % message loss, all seeds stay within Q.
- At 30 % loss or 2 steps of extra delay, at least 3 of 5 seeds keep a fall rate ≤ 0.05.
- When one leg's controller stops (its leg holds its last target), the robot does not fall in the evaluation episode
  in at least 3 of 5 seeds.
- The central form is reported under the same sensor delays; one computer stopping stops the whole robot.
- Run with the base gait (below).

**H6 — a faulty sensor (R; F2 of the 2026-11-27 expected-differences record).** The same fault is applied to both
forms: one leg's joint sensors are frozen at their value when the fault starts, or are given Gaussian noise. The leg,
the start time and the noise level are stated in the spec before the runs.

- **Expectation:** under the split form the disturbance stays mainly in the faulty leg; under the central form it
  spreads to all legs.
- **Measured:** each leg's command deviation, for both forms side by side, together with the falls. Command deviation
  is the root-mean-square difference of that leg's joint targets from the same evaluation episode without the fault
  (same seed and start state).
- **Pass condition (the shared rule for "differ"):** the expectation is shown if, over 5 seeds, the per-seed ranges of
  the *other* three legs' mean command deviation do not overlap, with the split form lower.
  - It is refuted if they do not overlap with the split form higher.
  - Otherwise the result is "no difference shown".
  - The faulty leg's own deviation and the falls are reported beside it. The outcome is reported either way.

### The base gait (for H2–H6 only; decided 2026-12-12, option (b) on #66)

- **What both forms get:** the same base gait, a fixed periodic joint pattern (a trot) that each policy corrects. The
  joint target is the base gait's value plus the policy's output.
- **What is identical:** the pattern, its period and its amplitudes are the same for both forms. They are stated in the
  spec pull request before any run.
- **Declared as a classical part (§1.6):** its computation per step (a few sine evaluations per leg) is counted in C,
  for the whole robot and per leg.
- **Status of the task:** this applies to this study only. gauss's own task stays "one task, no gait clock" (#25).
- **H1 stays the first result:** H1 is the result without a base gait, and is reported unchanged.
- **Q is unchanged:** the same bound is used (`gauss.quality`, the values above).

**H5 — training cost (T).** In a set-up where both forms reach Q, the split form needs as many environment steps as
the central form or more. At the equal-data points the split form's errors are not lower. At the equal-computation
points they may be lower, because its networks are smaller; this is reported as measured.

- This is the expected disadvantage written in the scope record.
- It is reported with the same weight as an advantage.

### When a difference counts as shown (§3)

The maintainer fixed one rule for every effect study on 2026-12-12 (gal#18, question 1, option A; relayed on #66):

- Two set-ups **differ** on a measure only when each is run with **at least 5 seeds** and their **per-seed ranges
  (minimum to maximum) do not overlap**. Otherwise the result is "no difference shown".
- No statistical test decides it.
- A mean and its standard error may be reported as extra information. They do not decide "differ".
- This replaces the earlier gauss rule ("the difference of the means is larger than twice its standard error") for
  this study. The scope record's rule is updated to match in the same pull request.
- The rule applies to measures that vary over seeds (Q, R, T). Counts that are exact (C, D) are compared as numbers.

## Fair-comparison conditions (§1)

| § | Condition | How gauss meets it |
|---|---|---|
| 1.1 | Same task | one task, one set of commands and test episodes, as fixed on #25 (no gait clock) |
| 1.2 | Same sensors | body sensors only, no camera; the split form sees a subset plus messages |
| 1.3 | Same training budget | 20 M environment steps, same PPO settings, same machine type. Compared on two axes, data and operation counts, at the points fixed above; CPU time is logged. **Equal hyperparameter trials:** both forms get the same number of trial settings, from the same listed set (widths included), stated in the specs before the runs. The one-seed diagnostics of #25 were not trials; they are reported as diagnostics |
| 1.4 | Same evaluation | 5 seeds per set-up, every seed reported |
| 1.5 | Model size by a stated rule | the smallest network that reaches Q in each form (scope record, M1); the widths tried are listed |
| 1.6 | Classical parts declared | the base gait (H2–H6), the same for both forms, declared and counted in C; none in H1 |
| 1.7 | Pinned inputs | gauss commit, erg commit `7c2f070`, MuJoCo 4.0.1, CPU model and threads recorded with every run |

## Limits (§5)

These are recorded, not measured:

- delay and timing on real hardware;
- real energy (until dyne's measurements apply);
- ease of use and of building.

In addition:

- Only one robot size is covered. Whether the split form learns a gait at A2 and Go2 sizes is open (scope record).
- Training metrics include exploration noise. A separate evaluation without noise is made only for policies that reach
  Q.

## Decisions (2026-12-12, all relayed by the coordinator on #66)

1. **Rule for "differ":** at least 5 seeds and per-seed ranges that do not overlap (gal#18 option A). Comment
   7640661379.
2. **A policy at Q for the split form:** option (b), the same base gait for both forms, in this study only. Two other
   options were weighed: (a) reporting only what exists, and (c) training the split form from the central policy.
   Comment 7641534814.
3. **The thresholds of H4:** as proposed, plus the shared sensor fault (H6). Comment 7641578496.

## Next steps

- Implement the base gait as an option that is off by default, so existing runs are unchanged. Count it in C.
- Add the training-operation counter that the equal-computation points need.
- Write the specs (`sweeps/`) with the trial settings listed, then run them. These are separate pull requests, each
  linked to #66.
- The second count for C is done (#68).
- Align this record with gal's definitions when gal PR #18 merges.
