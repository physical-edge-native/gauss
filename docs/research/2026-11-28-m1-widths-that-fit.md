# Which network widths fit the reference microcontroller (M1)

Date: 2026-11-28. Issue: #44. Research note written by an AI assistant (Claude Code) in a scheduled night run.
Nothing was trained for it. It is arithmetic on the network sizes, to show in advance where M1 can and cannot tell
the two forms apart. It changes no design record.

## The limit

From the [expected differences](../design/2026-11-27-expected-differences.md): a controller fits when its
parameters are within the limit of Dyne's `mlp-actor` on the ESP32-S3. The limit is 8,192 parameters for the full
variant and 2,048 for the small one. Once the time per multiply-add has been measured on that board (Dyne #156,
erg), the time per step must also be within half of the 20 ms control period.

Parameters and multiply-adds below use the formula in `gauss/train.py` (`mlp_size`): weights plus biases, for two
hidden layers of the same width, as in the width search.

## Quadrupeds (exact sizes from the code)

Sizes from `gauss/env.py`, with joint load in the observation (#25, coordinator's answer of 2026-11-29; updated
from the first version of this note, which had 33 and 45 inputs):

- one leg's split controller: 36 inputs, 7 outputs (3 joint targets and 4 learned message values);
- the central policy: 57 inputs (61 with foot contact), 12 outputs.

| Width | Split controller, parameters (multiply-adds) | Central, 57 inputs | Central, 61 inputs (foot contact) |
|---|---|---|---|
| 16 | 983 (944) | 1,404 | 1,468 |
| 32 | 2,471 (2,400) | 3,308 | 3,436 |
| 48 | 4,471 (4,368) | 5,724 | 5,916 |
| 64 | 6,983 (6,848) | 8,652 | 8,908 |
| 128 | 22,151 (21,888) | 25,484 | 25,996 |
| 256 | 77,063 (76,544) | 83,724 | 84,748 |

The robot size (erg's size, Go2, A2) does not change these numbers, because the observation and action sizes are the
same on every 12-joint quadruped. Only the width needed to reach Q can differ.

What follows:

- **At width 64 the split controller fits and the central policy does not.** With joint load, the central policy at
  width 64 has 8,652 parameters (8,908 with foot contact), over the 8,192 limit; a split controller has 6,983.
  Without load (the first version of this note) both fitted at 64. Both forms fit up to width 48, and neither from
  width 128.
- **So E4 can hold on a quadruped** if central needs width 64 or more to reach Q while split reaches it at 64 or
  less. If both reach Q at 48 or below, E4 is refuted on the quadrupeds.
- **The result depends on the exact inputs.** One sensor more or less per joint moves the central policy across the
  limit at width 64. The record should say that "fits" is checked with the inputs actually used.
- **The small variant (2,048) fits only width 16**, for either form.
- The default central network used so far (256, 128, 64; 56,780 parameters with load) is far over the limit. It is a
  training baseline, not a candidate for one microcontroller.

## Robot arm and humanoid (rough estimates, not from code)

The arm and humanoid tasks do not exist yet. The inputs below follow the quadruped's pattern: position, speed and
load and previous action per joint, the base IMU where the robot has a floating base, the command, a one-hot part
identifier, and two messages of 5 values. They are assumptions, to be replaced when the tasks are written.

| Robot and form | Inputs → outputs (assumed) | Width 32 | Width 48 | Width 64 | Width 128 |
|---|---|---|---|---|---|
| Arm, 7 joints, central | 31 → 7 | 2,311 | 4,231 | 6,663 | 21,511 |
| Arm, per joint | 24 → 5 | 2,021 | 3,797 | 6,085 | 20,357 |
| Humanoid G1 (29 joints), central | 127 → 29 | 6,109 | 9,917 | 14,237 | 36,637 |
| Humanoid G1, per limb (an arm, 7 joints) | 55 → 11 | 3,211 | 5,579 | 8,459 | 25,099 |
| Humanoid G1, per limb (a leg, 6 joints) | 52 → 10 | 3,082 | 5,386 | 8,202 | 24,586 |
| Humanoid H1 (19 joints), central | 87 → 19 | 4,499 | 7,507 | 11,027 | 30,227 |

What follows:

- **On the arm, splitting per joint saves almost nothing in parameters.** A per-joint controller has about as many
  inputs as the whole arm's central policy, because the central policy's input is small for 6–7 joints. So
  M1 cannot favour the split form on the arm, whatever the widths turn out to be. The arm's comparison rests on
  M3 and M4.
- **On the humanoid, the central policy stops fitting one width step earlier.** At width 48, the central G1 policy
  (9,917) is over the limit, while per-limb controllers (about 5,400–5,600) fit; at width 64 the per-limb
  controllers (about 8,200–8,500) are also just over it. This is the one robot where E4 can
  hold at equal widths. It agrees with the expectation in E2 that the central policy grows with the number of joints.

## Time per step (pending the measurement)

At 50 Hz, a split controller at width 64 needs 6,848 multiply-adds per step, about 0.34 million per second. Whether
that is within half of the 20 ms period depends on the time per multiply-add measured on the board. The ESP32-S3's
clock (up to 240 MHz) leaves a wide margin even at tens of cycles per multiply-add, but this is not counted as a
result until Dyne #156 / erg report the measurement, as the record says.

## Points for a later issue (not changed here)

- E4 could say explicitly that, on the quadrupeds, it depends only on the widths reached: it is refuted if both
  forms reach Q at width 48 or below.
- The arm could be marked as a robot where M1 is not expected to separate the forms, so that its result is not read
  as a finding about split control.
- With joint load the central policy at width 64 is just over the limit (8,652). A change to the inputs could move
  it back under. The record could say that "fits" is checked with the inputs actually used.
