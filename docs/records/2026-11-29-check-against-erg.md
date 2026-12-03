# Check against erg: K1 and K2, 2026-11-29

Written by `scripts/check_against_erg.py` (run by an AI assistant, Claude Code). The checks and their tolerances
are in docs/design/2026-11-27-expected-differences.md, "Check against erg at erg's size (stage 1)".

- erg commit: `7c2f070c554eb8df5da7c2c8f750ce30692f81b0` (the commit pinned in `gauss/models.py`)
- gauss commit: `ce687ad65c7214a9cab3c03e18d5682e2548bd30`
- MuJoCo: 4.0.1
- Machine: Linux 6.18.44-fc-v880, x86_64, Python 3.13.18

## K1. Simulation: pass

From erg's `robot.reset_standing`, 1,000 control steps (20 s) of joint targets
(standing pose + N(0, 0.2) rad, seed 0) were run in erg's `robot.load()` model and in gauss's
`sim.build_model("erg")`, on the same machine. Result: **bit-identical** `qpos` and `qvel` after every one of 1,000 control steps.

## K2. Standing: pass

`erg.body_targets.standing` on erg's model and on the model as gauss loads it. Result: **exactly equal**.

| Value | erg's model | gauss's model |
|---|---|---|
| `com_height` | 0.14309768525111766 | 0.14309768525111766 |
| `support_length` | 0.1700315832000009 | 0.1700315832000009 |
| `support_width` | 0.20267621098176897 | 0.20267621098176897 |
| `com_offset_x` | 0.00253440318111717 | 0.00253440318111717 |
| `com_offset_y` | 0.0 | 0.0 |
| `height_over_half_width` | 1.4120817096189895 | 1.4120817096189895 |
| `tipping_angle_deg` | 35.30514602303518 | 35.30514602303518 |
