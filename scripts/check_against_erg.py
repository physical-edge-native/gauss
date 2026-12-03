"""Run checks K1 and K2 of the check against erg, and write a record to docs/records/.

Written by an AI assistant (Claude Code). See docs/design/2026-11-27-expected-differences.md,
"Check against erg at erg's size (stage 1)", and the coordinator's answer of 2026-11-30 on #25.

Usage (from gauss's root, with erg checked out by hand at the pinned commit):

    git clone https://github.com/physical-edge-native/erg ../erg
    git -C ../erg checkout <commit pinned in gauss/models.py>
    python scripts/check_against_erg.py ../erg

K1: from erg's standing state, 1,000 control steps of seeded joint targets (standing pose + N(0, 0.2) rad) are
run in erg's simulator (erg.robot.load) and in gauss's (gauss.sim.build_model("erg")). qpos and qvel must be
bit-identical after every control step.
K2: erg.body_targets.standing on erg's model and on the model as gauss loads it must agree to 1e-9 (relative).

This is not run in CI: CI does not fetch erg's code (the contract covers erg's model file only). Every pull
request that moves the pin re-runs this script and adds a new record.
"""
from __future__ import annotations

import argparse
import datetime
import platform
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STEPS = 1000
SEED = 0
TARGET_NOISE = 0.2  # rad
K2_RTOL = 1e-9


def git_head(path: Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def git_clean(path: Path) -> bool:
    return subprocess.run(["git", "-C", str(path), "status", "--porcelain"], check=True, capture_output=True,
                          text=True).stdout.strip() == ""


def k1(erob, sim) -> tuple[bool, int]:
    """Return (bit-identical, number of control steps compared)."""
    me = erob.load()
    de = mujoco.MjData(me)
    mg = sim.build_model("erg")
    dg = mujoco.MjData(mg)
    erob.reset_standing(me, de)
    dg.qpos[:] = de.qpos
    dg.qvel[:] = de.qvel
    dg.ctrl[:] = de.ctrl
    mujoco.mj_forward(mg, dg)
    substeps = round(erob.CONTROL_PERIOD / me.opt.timestep)
    assert substeps == round(erob.CONTROL_PERIOD / mg.opt.timestep)
    rng = np.random.default_rng(SEED)
    for k in range(STEPS):
        u = erob.STAND + rng.normal(0.0, TARGET_NOISE, me.nu)
        de.ctrl[:] = u
        dg.ctrl[:] = u
        mujoco.mj_step(me, de, nstep=substeps)
        mujoco.mj_step(mg, dg, nstep=substeps)
        if de.qpos.tobytes() != dg.qpos.tobytes() or de.qvel.tobytes() != dg.qvel.tobytes():
            return False, k + 1
    return True, STEPS


def k2(erob, body_targets, sim) -> tuple[bool, bool, dict, dict]:
    """Return (within tolerance, exactly equal, erg's values, values on gauss's model)."""
    ours = body_targets.standing(erob.load())
    theirs = body_targets.standing(sim.build_model("erg"))
    assert ours.keys() == theirs.keys()
    close = all(np.isclose(theirs[k], ours[k], rtol=K2_RTOL, atol=0.0) for k in ours)
    exact = all(theirs[k] == ours[k] for k in ours)
    return close, exact, ours, theirs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("erg", type=Path, help="path to an erg checkout at the pinned commit")
    parser.add_argument("--out", type=Path, default=None, help="record file (default: docs/records/<date>-check-against-erg.md)")
    args = parser.parse_args()
    erg_path = args.erg.resolve()

    sys.path.insert(0, str(ROOT))
    from gauss import models, sim

    pinned = models.SOURCES["erg"].commit
    erg_commit = git_head(erg_path)
    if erg_commit != pinned:
        print(f"error: erg checkout is at {erg_commit}, but gauss pins {pinned}", file=sys.stderr)
        return 2
    if not git_clean(erg_path):
        print("error: the erg checkout has local changes", file=sys.stderr)
        return 2

    sys.path.insert(1, str(erg_path))
    from erg import body_targets
    from erg import robot as erob

    k1_ok, k1_steps = k1(erob, sim)
    k2_ok, k2_exact, ergs, gausss = k2(erob, body_targets, sim)

    today = datetime.date.today().isoformat()
    out = args.out or ROOT / "docs" / "records" / f"{today}-check-against-erg.md"
    gauss_commit = git_head(ROOT)
    gauss_note = "" if git_clean(ROOT) else " (with uncommitted changes)"
    machine = f"{platform.system()} {platform.release()}, {platform.machine()}, Python {platform.python_version()}"
    rows = "\n".join(f"| `{k}` | {ergs[k]!r} | {gausss[k]!r} |" for k in ergs)
    k1_text = (f"**bit-identical** `qpos` and `qvel` after every one of {STEPS:,} control steps" if k1_ok
               else f"**differs** first after control step {k1_steps}")
    k2_text = ("**exactly equal**" if k2_exact else
               ("equal to 1e-9 (relative), not exactly" if k2_ok else "**not** equal to 1e-9 (relative)"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"""# Check against erg: K1 and K2, {today}

Written by `scripts/check_against_erg.py` (run by an AI assistant, Claude Code). The checks and their tolerances
are in docs/design/2026-11-27-expected-differences.md, "Check against erg at erg's size (stage 1)".

- erg commit: `{erg_commit}` (the commit pinned in `gauss/models.py`)
- gauss commit: `{gauss_commit}`{gauss_note}
- MuJoCo: {mujoco.__version__}
- Machine: {machine}

## K1. Simulation: {"pass" if k1_ok else "FAIL"}

From erg's `robot.reset_standing`, {STEPS:,} control steps ({STEPS * erob.CONTROL_PERIOD:g} s) of joint targets
(standing pose + N(0, {TARGET_NOISE}) rad, seed {SEED}) were run in erg's `robot.load()` model and in gauss's
`sim.build_model("erg")`, on the same machine. Result: {k1_text}.

## K2. Standing: {"pass" if k2_ok else "FAIL"}

`erg.body_targets.standing` on erg's model and on the model as gauss loads it. Result: {k2_text}.

| Value | erg's model | gauss's model |
|---|---|---|
{rows}
""")
    print(f"K1 {'pass' if k1_ok else 'FAIL'}, K2 {'pass' if k2_ok else 'FAIL'}; record written to {out}")
    return 0 if k1_ok and k2_ok else 1


if __name__ == "__main__":
    sys.exit(main())
