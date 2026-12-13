"""Faults for the control effect study (#66: H4 and H6 of docs/design/2026-12-11-effect-study-control.md).

    python -m gauss.faults <run dir> [<run dir> ...] --out faults.json

Each policy is run with its mean action (no exploration noise) on gauss.evaluate's commands, scaled to the robot,
for SECONDS per command. The environment is the run's own: base gait, clock and sensors as in training. Every
command's episode is run once without a fault and once for each fault below, from the same start state. After a
fall the episode restarts from standing with the same command, and the fall is counted.

The faults are fixed here before the runs (coordinator's decision of 2026-12-13 on #66). Each starts at FAULT_START_S
and lasts to the end of the episode.

- Network (split form only; the central form has no messages): message loss 10 % and 30 %; extra delay 2 control
  steps.
- One leg's controller stopped: the front-left leg's joint targets, and in the split form its learned message values,
  are held at their last values. This is applied identically to both forms. In the central form it stands for the
  part of the one computer that drives that leg; the whole computer stopping, which stops the whole robot, is stated
  in the record, not simulated.
- One leg's joint sensors frozen: the front-left leg's joint positions, velocities and loads are held at their values
  at the fault's start.
- One leg's joint sensors with noise: Gaussian noise with standard deviations of 0.05 rad (position), 1.0 rad/s
  (velocity) and 0.1 of the force limit (load), on the front-left leg's joints.

Reported per run and fault:
- linear and yaw-rate errors after the first second, and falls per minute;
- for the sensor faults and the stopped controller, each leg's command deviation: the root-mean-square difference of
  that leg's joint targets from the same episode without the fault, from the fault's start until the first fall in
  either episode.

Written with an AI assistant.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .env import LEGS, WalkEnv
from .evaluate import SETTLE_S, commands_for
from .train import make_model

SECONDS = 10.0
FAULT_START_S = 2.0
FAULT_LEG = "FL"
SENSOR_SIGMA = (0.05, 1.0, 0.1)
FAULTS = {
    "none": {},
    "loss 10%": {"msg_loss": 0.1, "split_only": True},
    "loss 30%": {"msg_loss": 0.3, "split_only": True},
    "delay +2 steps": {"msg_delay": 2, "split_only": True},
    "FL controller stopped": {"stop": True},
    "FL sensors frozen": {"sensor": "freeze"},
    "FL sensors noisy": {"sensor": "noise"},
}


def _episode(env, ac, command, seconds):
    """One command's episode: errors after SETTLE_S, falls, and the joint targets of every step (NaN after the first
    fall, for the command deviation)."""
    env.reset()
    env.command = command.copy()
    obs = env._obs()
    n, settle = int(round(seconds / env.dt)), int(round(SETTLE_S / env.dt))
    lin, yaw, falls, ctrl, fallen = [], [], 0, [], False
    for _ in range(n):
        with torch.no_grad():
            a = ac.mean(torch.from_numpy(obs).float().unsqueeze(0))[0].numpy()
        obs, _, done, info = env.step(a)
        ctrl.append(np.full(env.nu, np.nan) if fallen or done else env.d.ctrl.copy())
        if done:
            falls += int(info["fell"])
            fallen = fallen or bool(info["fell"])
            env.command = command.copy()
            obs = env._obs()
            continue
        if env.t > settle:
            lin.append(info["lin_err"])
            yaw.append(info["yaw_err"])
    return lin, yaw, falls, np.array(ctrl)


def run_faults(run_dir: str, seconds: float = SECONDS, seed: int = 123) -> dict:
    s = torch.load(os.path.join(run_dir, "last.pt"), weights_only=False)
    torch.set_num_threads(1)
    hp, ec = s["hp"], dict(s["env_config"])
    form = ec["form"]
    base = {**ec, "episode_s": seconds + 1.0, "command_resample_s": 1e9, "msg_loss": 0.0, "msg_delay": 0,
            "msg_jitter": 0}
    start = None
    out = {"run": os.path.basename(run_dir.rstrip("/")), "form": form, "seed": s["seed"], "update": s["update"],
           "faults": {}}
    clean_ctrl = None
    for name, f in FAULTS.items():
        if f.get("split_only") and form != "split":
            continue
        cfg = dict(base)
        for k in ("msg_loss", "msg_delay"):
            if k in f:
                cfg[k] = f[k]
        env = WalkEnv(s["robot"], seed, 0, config=cfg)
        start = int(round(FAULT_START_S / env.dt))
        leg = LEGS.index(FAULT_LEG)
        if f.get("stop"):
            env.stop_fault = {"leg": leg, "start": start}
        if f.get("sensor"):
            env.sensor_fault = {"leg": leg, "start": start, "mode": f["sensor"], "sigma": SENSOR_SIGMA}
        ac = make_model(form, env.obs_dim, env.act_dim, env.critic_dim, hp["hidden"],
                        hp.get("critic_hidden", hp["hidden"]), 1.0)
        ac.load_state_dict(s["model"])
        lin, yaw, falls, ctrls = [], [], 0, []
        for cmd in commands_for(env.cfg):
            l, y, fa, c = _episode(env, ac, np.array(cmd, float), seconds)
            lin += l
            yaw += y
            falls += fa
            ctrls.append(c)
        row = {"lin_vel_err": round(float(np.mean(lin)), 4) if lin else None,
               "yaw_rate_err": round(float(np.mean(yaw)), 4) if yaw else None,
               "falls_per_minute": round(falls / (len(ctrls) * seconds / 60.0), 3)}
        if name == "none":
            clean_ctrl = ctrls
        elif f.get("stop") or f.get("sensor"):
            dev = []
            for i in range(len(LEGS)):
                j = env.leg_act[i]
                sq = [((c[start:, j] - c0[start:, j]) ** 2) for c, c0 in zip(ctrls, clean_ctrl)]
                sq = np.concatenate([x[~np.isnan(x).any(axis=1)] for x in sq])
                dev.append(round(float(np.sqrt(sq.mean())), 5) if len(sq) else None)
            row["command_deviation_rad"] = dict(zip(LEGS, dev))
        out["faults"][name] = row
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    results = []
    for r in args.runs:
        results.append(run_faults(r, args.seconds))
        print(json.dumps(results[-1]), flush=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
