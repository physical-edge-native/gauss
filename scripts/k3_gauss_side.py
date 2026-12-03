"""Measure gauss's side of check K3 against erg: the share of erg-style commands reached by gauss's central policy.

Written by an AI assistant (Claude Code). See docs/design/2026-11-27-expected-differences.md, "Check against erg at
erg's size (stage 1)", row K3, and the coordinator's answer of 2026-12-03 on #25 (option (a)).

    python scripts/k3_gauss_side.py runs/erg-central-*/last.pt --out k3.json

Commands: 100, drawn as erg.env.draw_command draws them (uniform in [-COMMAND_MAX, COMMAND_MAX], each component),
called in turn on numpy's default generator seeded with --seed. For each command the robot starts from standing and
walks 10 s (erg.env.REACH_SECONDS) with the mean action. The mean velocity over those 10 s (forward and sideways in
the body frame, and yaw rate) is compared with the command.

gauss's provisional reading of erg's pass condition: a command counts as reached if there is no fall in the 10 s and
each component of the mean velocity is within 20 % (erg.env.REACH_TOLERANCE) of the commanded value, or within 20 %
of COMMAND_MAX for that component, whichever is larger. Because no component of a command exceeds COMMAND_MAX, this
is a fixed tolerance per component: 0.046 m/s forward, 0.024 m/s sideways, 0.16 rad/s turning.

A second, relative reading is reported beside it until erg answers (physical-edge-native/erg#163): 20 % of the
commanded component, with a floor of 5 % of COMMAND_MAX. The per-command means are kept in the output, so that K3 can be re-computed under another reading without rerunning.
This is not a pass or fail against erg: erg has no central result evaluated this way yet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gauss import machine  # noqa: E402
from gauss.env import WalkEnv  # noqa: E402
from gauss.train import make_model  # noqa: E402

# erg.env at erg 7c2f070 (the commit pinned in gauss/models.py).
COMMAND_MAX = np.array([0.23, 0.12, 0.8])  # m/s, m/s, rad/s
REACH_SECONDS = 10.0
REACH_TOLERANCE = 0.2
N_COMMANDS = 100


def draw_commands(seed: int, n: int = N_COMMANDS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([rng.uniform(-COMMAND_MAX, COMMAND_MAX) for _ in range(n)])


RELATIVE_FLOOR = 0.05  # of COMMAND_MAX, for the second (relative) reading


def reached(command: np.ndarray, mean: np.ndarray, fell: bool) -> bool:
    """gauss's provisional reading (a fixed tolerance per component)."""
    tol = REACH_TOLERANCE * np.maximum(np.abs(command), COMMAND_MAX)
    return (not fell) and bool(np.all(np.abs(mean - command) <= tol))


def reached_relative(command: np.ndarray, mean: np.ndarray, fell: bool) -> bool:
    """Second reading, reported beside the first until erg answers (erg#163): 20 % of the commanded component, with a
    floor of RELATIVE_FLOOR * COMMAND_MAX."""
    tol = np.maximum(REACH_TOLERANCE * np.abs(command), RELATIVE_FLOOR * COMMAND_MAX)
    return (not fell) and bool(np.all(np.abs(mean - command) <= tol))


def run(path: str, commands: np.ndarray, env_seed: int = 123) -> dict:
    s = torch.load(path, weights_only=False)
    torch.set_num_threads(1)
    hp, ec = s["hp"], s.get("env_config", {})
    form = hp.get("form", "central")
    config = {"episode_s": REACH_SECONDS + 1.0, "command_resample_s": 1e9, "form": form,
              "obs_foot_contact": ec.get("obs_foot_contact", False), "msg_loss": 0.0, "msg_delay": 0, "msg_jitter": 0}
    env = WalkEnv(s["robot"], env_seed, 0, config=config)
    ac = make_model(form, env.obs_dim, env.act_dim, env.critic_dim, hp["hidden"],
                    hp.get("critic_hidden", hp["hidden"]), 1.0)
    ac.load_state_dict(s["model"])
    n = int(round(REACH_SECONDS / env.dt))
    rows = []
    for cmd in commands:
        env.reset()
        env.command = cmd.copy()
        obs = env._obs()
        vel, fell = [], False
        for _ in range(n):
            with torch.no_grad():
                a = ac.mean(torch.from_numpy(obs).float().unsqueeze(0))[0].numpy()
            obs, _, done, info = env.step(a)
            R = env._rot()
            vb = R.T @ env.d.qvel[0:3]
            vel.append((vb[0], vb[1], env.d.qvel[5]))
            if done:
                fell = bool(info["fell"])
                break
        mean = np.mean(vel, axis=0)
        rows.append({"command": [round(float(x), 4) for x in cmd], "mean": [round(float(x), 4) for x in mean],
                     "fell": fell, "reached": reached(cmd, mean, fell),
                     "reached_relative": reached_relative(cmd, mean, fell)})
    return {"checkpoint": path, "robot": s["robot"], "form": form, "update": s["update"], "env_steps": s["env_steps"],
            "share_reached": sum(r["reached"] for r in rows) / len(rows),
            "share_reached_relative": sum(r["reached_relative"] for r in rows) / len(rows),
            "falls": sum(r["fell"] for r in rows),
            "commands": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--seed", type=int, default=0, help="seed of the command draw")
    ap.add_argument("--out", help="write the result as JSON here")
    args = ap.parse_args(argv)
    commands = draw_commands(args.seed)
    runs = []
    for p in args.checkpoints:
        r = run(p, commands)
        print(f"{p}: share reached {r['share_reached']:.2f} (relative reading {r['share_reached_relative']:.2f}), "
              f"falls {r['falls']}", flush=True)
        runs.append(r)
    shares = np.array([r["share_reached"] for r in runs])
    rel = np.array([r["share_reached_relative"] for r in runs])
    res = {"reading": "gauss provisional: |mean - command| <= 0.2 * max(|command|, COMMAND_MAX) per component, no fall",
           "reading_relative": "|mean - command| <= max(0.2 * |command|, 0.05 * COMMAND_MAX) per component, no fall",
           "command_seed": args.seed, "n_commands": len(commands), "seconds": REACH_SECONDS,
           "share_mean": float(shares.mean()), "share_std": float(shares.std(ddof=1)) if len(shares) > 1 else None,
           "share_relative_mean": float(rel.mean()),
           "share_relative_std": float(rel.std(ddof=1)) if len(rel) > 1 else None,
           "runs": runs, "machine": machine.describe()}
    print(f"mean share reached {res['share_mean']:.3f} (std over seeds {res['share_std']}); relative reading "
          f"{res['share_relative_mean']:.3f} (std {res['share_relative_std']})")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
