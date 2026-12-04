# Stage 1 in the cloud: resumable runs in chunks

Date: 2026-12-02. Issue: #58 (part of #25). Written by an AI assistant (Claude Code) within the maintainer's decision
of 2026-12-02 (#58): stage 1, at erg's size, runs in cloud sessions, not on the maintainer's PC.

## Decided (2026-12-02, maintainer)

| Item | Decision |
|---|---|
| Where stage 1 trains | in scheduled cloud sessions; this replaces, for stage 1, the rule of 2026-11-25 (docs/design/2026-11-25-scope.md, "Where training runs") that long runs happen on the maintainer's PC |
| What runs first | the central policy at erg's size, 5 seeds; the split form is not trained before Q is fixed |
| Q | fixed by the maintainer after the central 5 seeds (proposal in #25, `needs-maintainer`) |
| Cost estimate | about 42–70 CPU hours on a 4-thread machine for the whole of stage 1 |

## Why chunks

A command in a cloud session runs at most about 2 hours in the background, and the container is reclaimed after a
period of inactivity. So a run is cut into **chunks of at most 85 minutes of training**, and everything needed to go on
lives outside the container between chunks. Each chunk runs in a fresh session started by a scheduled firing, so no
firing carries a long conversation.

## How a chunk works

`scripts/stage1-chunk.sh <spec> [minutes]` (one chunk) calls `python -m gauss.stage1`:

1. **Store.** The never-merged branch **`stage1-runs`** of this repository is checked out into `.stage1-store/`
   (created as an orphan branch the first time). It holds, per sweep and run, only small files:
   `config.json`, `log.jsonl`, `last.pt` (one checkpoint of about 3 MB, replaced each chunk), `done.json`,
   `train.out`, and the sweep's `progress.md`. The periodic `model_*.pt` snapshots are deleted after each chunk.
   - Why a branch: it needs no new service, account or secret, keeps the results next to the code, and is visible
     to the maintainer and the coordinator. The history grows by about 3 MB per chunk (about 20 chunks for the
     central 5 seeds at the proposed budget), which is acceptable. GitHub releases or an outside bucket were not
     chosen: a release is a public artefact the maintainer controls, and a bucket needs credentials.
   - The branch is never merged. Results that are reported (the Q proposal, the comparison) are copied into
     `docs/records/` on a normal branch with a pull request.
2. **Lock.** The chunk writes `lock.json` to the store, commits and pushes it. If the push fails because another
   chunk pushed first, or a lock younger than 3 hours is there, it stops with exit status 3. A lock older than
   3 hours is left by a chunk that died and is ignored.
3. **Which run.** `gauss.stage1` takes the runs in `gauss.sweep.plan`'s order and continues the **first run that is
   not finished**. A run is finished when its `done.json` has at least the budget's updates **and was written for
   the same spec** (a digest of the spec). Raising the budget therefore continues finished runs instead of skipping
   them. One run is trained at a time, with the spec's workers and threads (4 and 4).
4. **Train.** `python -m gauss.train --resume --minutes 85 ...`: train.py continues from `last.pt`, stops at the end
   of an update once the time is up, and saves `last.pt`.
5. **Save.** `done.json` is written when the budget is reached, `progress.md` is rewritten, and the store is
   committed and pushed (with retries on network errors). The lock is removed in the same commit.

If the container dies in the middle of a chunk, only that chunk's work is lost: the next firing finds the lock stale
after 3 hours and continues from the last pushed checkpoint.

## Determinism across chunks

A chunked run gives **the same result as the same run unbroken, bit for bit**: train.py restores the networks, the
optimiser, the random generator, the learning rate and every environment's state from `last.pt` (checked since #14),
and drops log lines written after the checkpoint. `tests/test_stage1.py` checks it with a tiny run on erg's robot:
two chunks of 2 updates give the same log, update by update, and the same parameter digest as one run of 4 updates.
The test runs in CI with the other tests (`python -m pytest`); `scripts/ci-check.sh` does not run Python, so the test
is not placed there as #58 first suggested.

Determinism holds on the same kind of machine, torch version and thread count (train.py's rule). The machine of every
chunk is in `config.json` and `train.out`; if a firing lands on a different kind of CPU, the run is still valid but is
no longer bit-identical to an unbroken run, and the record says so.

A checkpoint is continued only with the same task settings: train.py refuses a `last.pt` made with other
environment settings, network sizes or numbers of environments. After a change of the task (a merged pull request that
changes the reward, the observation or the robot model), the sweep gets a new spec file, so its runs go to a new
directory of the store.

## The first sweep: central at erg's size

`sweeps/erg-central.json`: robot erg, central form, train.py's default width (256, 128, 64), foot contact on (the
same sensors as the split form), seeds 0–4, 512 environments × 24 steps per update, 4 workers and 4 threads.

**Budget: 20 M environment steps per seed (proposal).** In an 8-minute first look (#25, 2026-12-01) the central policy
at erg's size ran at about 5,700 environment steps per second on 4 threads, and its tracking was still improving at
2.65 M steps. At that speed 20 M steps take about 1 hour per seed: 5 seeds are about 5 hours, about 20 CPU hours,
within the estimate for stage 1. If the learning curves are still rising at 20 M, the budget is raised in the spec and
the runs continue; Q is proposed only from curves that have levelled off.

## After the central sweep: the split form's width search

Added 2026-12-04 (#25). Q was fixed on 2026-12-04 ([record](../records/2026-12-04-erg-central-and-q.md)). The split
form is trained one width at a time, from the smallest, with one spec per width: `sweeps/erg-split-16.json` first,
then `erg-split-32.json` and so on, each written only if the width before it did not reach Q (fewer than 3 of 5
seeds). The chunk runner is unchanged: `scripts/stage1-chunk.sh sweeps/erg-split-16.json 85`. At 20 M steps per seed
this is about 5 CPU-hours of chunks per width if the split form runs at the central form's speed.

A width is settled as soon as its outcome is certain: once 3 of its 5 seeds have finished without reaching Q, the
remaining seeds are not run and the next width starts. Width 16 was settled this way on 2026-12-04 (seeds 0, 1 and 2
missed Q; seeds 3 and 4 were not run), and `sweeps/erg-split-32.json` followed.

## Progress

Each firing posts the sweep's `progress.md` (runs, updates, environment steps, CPU hours, latest tracking errors and
fall rate) as one comment in #25, which it edits on later firings instead of adding new ones.

## What the scheduled firing must contain

Set up by the coordinator once this runner is merged (#58):

- **A fresh session on each firing**, in the gauss environment, with permission to push to the `stage1-runs` branch
  only.
- **Steps:**
  1. `git fetch origin && git checkout main && git pull`;
  2. `pip install -e ".[test,train]"` (CPU torch);
  3. `python -m gauss.models fetch`;
  4. `scripts/stage1-chunk.sh sweeps/erg-central.json 85`;
  5. post or edit the progress comment in #25 with the contents of `.stage1-store/erg-central/progress.md`.
- **Exit status:** 3 means another chunk is running, so stop without comment. Any other non-zero status: comment once
  in #58 with the last lines of the run's `train.out` and stop.
- **When every run is finished** (the chunk prints "every run of the sweep is finished"): say so in #25 and stop.
  Posting the Q proposal is a separate step with `needs-maintainer`.
- **How often:** every 2 hours, at times that do not collide with the repositories' night runs (1:00, 3:00, 5:00,
  7:00, 9:00 JST) or the coordinator's runs (45 minutes later). A chunk takes up to 85 minutes of training plus setup.
- **Never:** merge, push to main, change `in-progress` issues, or train the split form before Q is fixed.

## Options considered

- **Store on the maintainer's PC** (the 2026-11-25 rule): rejected by the maintainer's decision of 2026-12-02.
- **One long-lived session that resumes itself**: each firing would carry the whole conversation, which grows costly;
  a fresh session per chunk was chosen (#58).
- **GitHub release assets or an outside bucket for checkpoints**: see the store above.
- **Several runs at once in a chunk**: the cloud machine has 4 threads, and one run already uses 4 workers.
