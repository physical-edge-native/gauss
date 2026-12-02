#!/usr/bin/env bash
# One chunk of stage 1 in a cloud session (#58, docs/design/2026-12-02-stage1-in-the-cloud.md).
#
#   scripts/stage1-chunk.sh sweeps/erg-central.json [minutes]
#
# Checks out the never-merged branch stage1-runs into .stage1-store (created as an orphan branch the first time),
# takes a lock there, runs one chunk of at most <minutes> of training (default 85) with gauss.stage1, and commits and
# pushes the small result files. Run it from an up-to-date main, with the models fetched (python -m gauss.models fetch).
# Exit status: 0 after a chunk or when every run is finished (the last line says which), 3 when another chunk holds
# the lock, other values on errors.
set -euo pipefail
cd "$(dirname "$0")/.."

spec=${1:?usage: scripts/stage1-chunk.sh <spec> [minutes]}
minutes=${2:-85}
branch=stage1-runs
store=.stage1-store
stale_s=$((3 * 3600))  # a lock older than this is left by a chunk that died
trailer=$'\n\nWritten by an AI assistant (Claude Code) in a scheduled stage 1 chunk.'

push() {  # push the store branch, retrying network errors
  local i
  for i in 1 2 3 4; do
    if git -C "$store" push -q origin "HEAD:$branch"; then return 0; fi
    git -C "$store" fetch -q origin "$branch" 2>/dev/null || true
    if git -C "$store" rev-parse -q --verify "origin/$branch" >/dev/null \
      && ! git -C "$store" merge-base --is-ancestor "origin/$branch" HEAD; then
      return 1  # someone else pushed first: not a network error
    fi
    sleep $((2 ** i))
  done
  return 1
}

rm -rf "$store"
git worktree prune
if git fetch -q origin "$branch" 2>/dev/null; then
  git worktree add -q -B "$branch" "$store" "origin/$branch"
else
  git worktree add -q --detach "$store"
  git -C "$store" checkout -q --orphan "$branch"
  git -C "$store" rm -rq --cached . && find "$store" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
  printf '%s\n' "Results of stage 1 runs (#58). Written by gauss/stage1.py; never merged into main." > "$store/README.md"
fi

lock="$store/lock.json"
now=$(date -u +%s)
if [ -f "$lock" ]; then
  since=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['since'])" "$lock")
  if [ $((now - since)) -lt "$stale_s" ]; then
    echo "another chunk holds the lock since $(date -u -d "@$since" +%FT%TZ 2>/dev/null || echo "$since"); stopping"
    exit 3
  fi
fi
printf '{"since": %s, "spec": "%s", "commit": "%s"}\n' "$now" "$spec" "$(git rev-parse --short HEAD)" > "$lock"
git -C "$store" add -A
git -C "$store" commit -q -m "Start a chunk of $(basename "$spec")$trailer"
if ! push; then
  echo "could not take the lock (another chunk started at the same time); stopping"
  exit 3
fi

set +e
python -m gauss.stage1 "$spec" --store "$store" --minutes "$minutes"
rc=$?
set -e
rm -f "$lock"
git -C "$store" add -A
git -C "$store" commit -q -m "Chunk of $(basename "$spec") (exit $rc, gauss $(git rev-parse --short HEAD))$trailer"
push
exit "$rc"
