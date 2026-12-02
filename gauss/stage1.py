"""Run a sweep in chunks of limited wall time, for cloud sessions that live at most about two hours (#58).

    python -m gauss.stage1 sweeps/erg-central.json --store <dir> --minutes 85
    python -m gauss.stage1 sweeps/erg-central.json --store <dir> --status        # the progress table only

Each call does one chunk: it takes the first run of the sweep (in gauss.sweep.plan's order) that is not finished,
continues it from its checkpoint in <store>/<sweep name>/<run>/ for at most --minutes of training (train.py stops at
the end of an update and saves last.pt), marks it finished when it reaches the budget, and rewrites
<store>/<sweep name>/progress.md. It runs one run at a time, with the spec's workers and threads.

<store> is a directory that outlives the container. scripts/stage1-chunk.sh keeps it on the never-merged branch
`stage1-runs` of this repository and commits and pushes it after every chunk. Only small files are kept there:
config.json, log.jsonl, last.pt (one checkpoint of about 3 MB, replaced each chunk), done.json and progress.md.
The periodic model_*.pt snapshots are deleted after each chunk.

A chunked run gives the same result as the same run unbroken (train.py resumes bit for bit from last.pt;
tests/test_stage1.py checks it). A run is continued only with the same task settings: train.py refuses a checkpoint
made with other settings, and a finished run is skipped only if its done.json was written for the same spec.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

from .sweep import _last_log, _read_json, plan

KEEP = ("config.json", "log.jsonl", "last.pt", "done.json", "train.out")


def spec_digest(spec: dict) -> str:
    """Identifies the spec a run was finished under (budget, options and grid)."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def sweep_dir(spec_path: str, store: str) -> str:
    return os.path.join(store, os.path.splitext(os.path.basename(spec_path))[0])


def is_done(run_dir: str, run: dict, digest: str) -> bool:
    done = _read_json(os.path.join(run_dir, "done.json"))
    return bool(done) and done.get("updates", 0) >= run["updates"] and done.get("spec_digest") == digest


def progress(spec: dict, out: str) -> list[dict]:
    digest = spec_digest(spec)
    rows = []
    for r in plan(spec):
        d = os.path.join(out, r["name"])
        rec = _last_log(d) or {}
        state = "finished" if is_done(d, r, digest) else ("started" if os.path.exists(os.path.join(d, "last.pt"))
                                                          else "waiting")
        rows.append({"name": r["name"], "state": state, "updates": rec.get("update", 0), "budget": r["updates"],
                     "env_steps": rec.get("env_steps", 0), "wall_s": rec.get("wall_s"), "cpu_s": rec.get("cpu_s"),
                     "lin_vel_err": rec.get("lin_vel_err"), "yaw_rate_err": rec.get("yaw_rate_err"),
                     "fall_rate": rec.get("fall_rate")})
    return rows


def progress_md(spec: dict, out: str, title: str) -> str:
    rows = progress(spec, out)
    lines = [f"### {title}", "",
             f"Updated {datetime.now(timezone.utc).isoformat(timespec='minutes')}. "
             f"{sum(r['state'] == 'finished' for r in rows)} of {len(rows)} runs finished.", "",
             "| run | state | updates | env steps | CPU h | linear error (m/s) | yaw error (rad/s) | fall rate |",
             "|---|---|---|---|---|---|---|---|"]

    def f(x, p):
        return "–" if x is None else f"{x:.{p}f}"

    for r in rows:
        cpu_h = None if r["cpu_s"] is None else r["cpu_s"] / 3600
        lines.append(f"| {r['name']} | {r['state']} | {r['updates']}/{r['budget']} | {r['env_steps']:,} | "
                     f"{f(cpu_h, 1)} | {f(r['lin_vel_err'], 3)} | {f(r['yaw_rate_err'], 3)} | "
                     f"{f(r['fall_rate'], 3)} |")
    return "\n".join(lines) + "\n"


def tidy(run_dir: str) -> None:
    """Keep only the small files that the store holds."""
    for p in glob.glob(os.path.join(run_dir, "*")):
        if os.path.basename(p) not in KEEP:
            os.remove(p)


def chunk(spec: dict, out: str, minutes: float | None, title: str, chunk_updates: int | None = None,
          quiet: bool = False) -> dict | None:
    """Advance the first unfinished run by one chunk. Returns what was done, or None when every run is finished."""
    digest = spec_digest(spec)
    os.makedirs(out, exist_ok=True)
    run = next((r for r in plan(spec) if not is_done(os.path.join(out, r["name"]), r, digest)), None)
    if run is None:
        with open(os.path.join(out, "progress.md"), "w") as f:
            f.write(progress_md(spec, out, title))
        return None
    d = os.path.join(out, run["name"])
    os.makedirs(d, exist_ok=True)
    before = (_last_log(d) or {}).get("update", 0)
    args = list(run["train_args"])
    if chunk_updates is not None:  # for tests: a chunk of a fixed number of updates instead of a time limit
        i = args.index("--updates")
        args[i + 1] = str(min(run["updates"], before + chunk_updates))
    if minutes is not None:
        args += ["--minutes", str(minutes)]
    cmd = [sys.executable, "-m", "gauss.train", "--out", d, "--resume", *args] + (["--quiet"] if quiet else [])
    with open(os.path.join(d, "train.out"), "a") as logf:
        logf.write(f"# {datetime.now(timezone.utc).isoformat(timespec='seconds')} {' '.join(cmd)}\n")
        logf.flush()
        rc = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT, env=os.environ.copy())
    rec = _last_log(d) or {}
    finished = rc == 0 and rec.get("update", 0) >= run["updates"]
    if finished:
        with open(os.path.join(d, "done.json"), "w") as f:
            json.dump({"updates": rec["update"], "env_steps": rec["env_steps"], "param_digest": rec.get("param_digest"),
                       "spec_digest": digest}, f)
    tidy(d)
    with open(os.path.join(out, "progress.md"), "w") as f:
        f.write(progress_md(spec, out, title))
    result = {"run": run["name"], "returncode": rc, "updates_before": before, "updates_after": rec.get("update", 0),
              "budget": run["updates"], "finished": finished}
    if not quiet:
        print(json.dumps(result), flush=True)
    if rc != 0:
        raise SystemExit(f"train.py exited with {rc} for {run['name']}; see {os.path.join(d, 'train.out')}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("spec")
    ap.add_argument("--store", required=True, help="directory kept between chunks (the stage1-runs branch)")
    ap.add_argument("--minutes", type=float, default=85.0, help="training time of this chunk (default 85)")
    ap.add_argument("--status", action="store_true", help="print the progress table and stop")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    with open(args.spec) as f:
        spec = json.load(f)
    out = sweep_dir(args.spec, args.store)
    title = f"Stage 1 progress: {os.path.basename(args.spec)}"
    if args.status:
        print(progress_md(spec, out, title), end="")
        return None
    result = chunk(spec, out, args.minutes, title, quiet=args.quiet)
    if result is None:
        print("every run of the sweep is finished", flush=True)
    return result


if __name__ == "__main__":
    main()
