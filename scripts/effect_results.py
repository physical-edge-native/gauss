"""Tables for the results record of the control effect study (#66; docs/design/2026-12-11-effect-study-control.md).

    python scripts/effect_results.py <store>   # <store>: a checkout of the branch stage1-runs

For every run of the four effect-study sweeps it reads the training log, and prints Markdown tables:

- Q: the update and environment steps at which the run starts to hold the Q bound for 20 updates (as gauss.quality
  reports it), or "-";
- learning curves read at the equal-data points (5, 10 and 20 M environment steps) and at the equal-computation
  points. The latter are the training multiply-adds (gauss.train.training_macs) that the form with the smaller count
  per update reaches at those steps. At each point the value per seed is the mean over the last 20 updates up to it;
- "differ" by the shared rule: at least 5 seeds per set-up and per-seed ranges that do not overlap.

The forms are compared in pairs of trial settings: central 256-128-64 against split 32 x 32, and central 512-256-128
against split 64 x 64. Written with an AI assistant.
"""
import json
import os
import sys

from gauss import train

SWEEPS = {"central": ["effect-erg-central", "effect-erg-central-512"],
          "split": ["effect-erg-split", "effect-erg-split-64"]}
PAIRS = [("effect-erg-central", "effect-erg-split"), ("effect-erg-central-512", "effect-erg-split-64")]
Q = {"lin_vel_err": 0.035, "yaw_rate_err": 0.22, "fall_rate": 0.05}
HOLD = 20
DATA_POINTS = [5_000_000, 10_000_000, 20_000_000]
MEASURES = ["lin_vel_err", "yaw_rate_err", "fall_rate"]


def runs(store, sweep):
    d = os.path.join(store, sweep)
    out = []
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if not os.path.isfile(os.path.join(p, "log.jsonl")):
            continue
        with open(os.path.join(p, "config.json")) as f:
            cfg = json.load(f)
        with open(os.path.join(p, "log.jsonl")) as f:
            log = [json.loads(x) for x in f if x.strip()]
        hp, hidden = cfg["ppo"], cfg["ppo"]["hidden"]
        macs = train.training_macs(cfg["form"], cfg["obs_dim"], cfg["act_dim"], cfg["critic_obs_dim"], hidden,
                                   hp["critic_hidden"], hp)["per_update"]
        out.append({"name": name, "seed": cfg["seed"], "log": log, "macs_per_update": macs})
    return out


def value(rec, key):
    v = rec.get(key)
    if v is None and key == "fall_rate":  # no episode ended in that update: no falls (as gauss.quality)
        return 0.0
    return v


def read_at(log, last_update, key):
    """Mean of `key` over the HOLD updates up to and including `last_update`."""
    window = [value(r, key) for r in log if last_update - HOLD < r["update"] <= last_update]
    return sum(window) / len(window)


def update_at_steps(log, steps):
    return max(r["update"] for r in log if r["env_steps"] <= steps)


def first_q(log):
    ok = 0
    for r in log:
        ok = ok + 1 if all(value(r, k) is not None and value(r, k) <= b for k, b in Q.items()) else 0
        if ok == HOLD:  # reported at the first update of the held window, as gauss.quality reports it
            first = r["update"] - HOLD + 1
            return first, next(x["env_steps"] for x in log if x["update"] == first)
    return None


def differ(a, b):
    """The shared rule: at least 5 seeds each, and per-seed ranges that do not overlap."""
    if len(a) < 5 or len(b) < 5:
        return "too few seeds"
    if max(a) < min(b):
        return "differ (first lower)"
    if max(b) < min(a):
        return "differ (second lower)"
    return "no difference shown"


def fmt(xs):
    return ", ".join(f"{x:.3f}" for x in xs)


def main(store):
    data = {s: runs(store, s) for form in SWEEPS for s in SWEEPS[form]}
    print("## Q per run\n")
    print("| sweep | seed | Q first held at (update, env steps) | linear error at 20 M | yaw error at 20 M | fall rate at 20 M |")
    print("|---|---|---|---|---|---|")
    for s, rs in data.items():
        for r in rs:
            q = first_q(r["log"])
            last = r["log"][-1]["update"]
            print(f"| {s} | {r['seed']} | {f'{q[0]}, {q[1]:,}' if q else '-'} | "
                  + " | ".join(f"{read_at(r['log'], last, k):.3f}" for k in MEASURES) + " |")
    for a, b in PAIRS:
        ra, rb = data[a], data[b]
        print(f"\n## {a} against {b}\n")
        print("| point | measure | " + a + " (per seed) | " + b + " (per seed) | shared rule |")
        print("|---|---|---|---|---|")
        per_update = {a: ra[0]["macs_per_update"], b: rb[0]["macs_per_update"]}
        small = min(per_update, key=per_update.get)
        for steps in DATA_POINTS:
            ua = [update_at_steps(r["log"], steps) for r in ra]
            ub = [update_at_steps(r["log"], steps) for r in rb]
            for k in MEASURES:
                xa = [read_at(r["log"], u, k) for r, u in zip(ra, ua)]
                xb = [read_at(r["log"], u, k) for r, u in zip(rb, ub)]
                print(f"| {steps / 1e6:.0f} M steps | {k} | {fmt(xa)} | {fmt(xb)} | {differ(xa, xb)} |")
        for steps in DATA_POINTS:
            u_small = update_at_steps(data[small][0]["log"], steps)
            macs = u_small * per_update[small]
            ups = {s: min(int(macs // per_update[s]), data[s][0]["log"][-1]["update"]) for s in (a, b)}
            for k in MEASURES:
                xa = [read_at(r["log"], ups[a], k) for r in ra]
                xb = [read_at(r["log"], ups[b], k) for r in rb]
                print(f"| {macs / 1e12:.1f} T multiply-adds ({small} at {steps / 1e6:.0f} M steps; updates "
                      f"{ups[a]} / {ups[b]}) | {k} | {fmt(xa)} | {fmt(xb)} | {differ(xa, xb)} |")


if __name__ == "__main__":
    main(sys.argv[1])
