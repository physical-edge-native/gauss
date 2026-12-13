# Check against erg: K1 and K2, 2026-12-13

Written by `scripts/check_against_erg.py` (run by an AI assistant, Claude Code). The checks and their tolerances
are in docs/design/2026-11-27-expected-differences.md, "Check against erg at erg's size (stage 1)".

- erg commit: `a8655b5cb538161941d993dcfa126d764ed5e57d` (the commit pinned in `gauss/models.py`)
- gauss commit: `59d95b23026bea156361e9008d66730558a6c845`
- MuJoCo: 4.0.1
- Machine: Linux 6.18.44-fc-v1607, x86_64, Python 3.13.18

## K1. Simulation: pass

From erg's `robot.reset_standing`, 1,000 control steps (20 s) of joint targets
(standing pose + N(0, 0.2) rad, seed 0) were run in erg's `robot.load()` model and in gauss's
`sim.build_model("erg")`, on the same machine. Result: **bit-identical** `qpos` and `qvel` after every one of 1,000 control steps.

## K2. Standing: pass

`erg.body_targets.standing` on erg's model and on the model as gauss loads it. Result: **exactly equal**.

| Value | erg's model | gauss's model |
|---|---|---|
| `com_height` | 0.14089479442823896 | 0.14089479442823896 |
| `support_length` | 0.17002131100772921 | 0.17002131100772921 |
| `support_width` | 0.20315888487969763 | 0.20315888487969763 |
| `com_offset_x` | 0.0019602651908394086 | 0.0019602651908394086 |
| `com_offset_y` | 0.00031398543170184725 | 0.00031398543170184725 |
| `height_over_half_width` | 1.3870404389320319 | 1.3870404389320319 |
| `tipping_angle_deg` | 35.790077363981815 | 35.790077363981815 |
