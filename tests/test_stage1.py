"""The chunked runner for stage 1 in the cloud (#58): a run split into chunks gives the same result as the same run
unbroken, bit for bit; finished runs are skipped only under the same spec; only small files are kept."""
import json
import os

import pytest

torch = pytest.importorskip("torch")

from gauss import stage1  # noqa: E402

SPEC = {"budget_env_steps": 4 * 4 * 8, "num_envs": 4, "steps_per_env": 8, "workers_per_run": 2, "threads_per_run": 1,
        "args": ["--foot-contact"], "grid": {"robot": ["erg"], "form": ["central"], "hidden": [[16, 16]], "seed": [0]}}
KEYS = ("update", "env_steps", "loss_pi", "loss_v", "entropy", "kl", "mean_step_reward", "param_digest")


def _log(run_dir):
    with open(os.path.join(run_dir, "log.jsonl")) as f:
        return [{k: rec[k] for k in KEYS} for rec in map(json.loads, f)]


def test_chunked_run_equals_unbroken_run(tmp_path):
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    r = stage1.chunk(SPEC, str(whole), None, "t", quiet=True)
    assert r["finished"] and r["updates_after"] == 4
    a = stage1.chunk(SPEC, str(parts), None, "t", chunk_updates=2, quiet=True)
    assert not a["finished"] and a["updates_after"] == 2
    b = stage1.chunk(SPEC, str(parts), None, "t", chunk_updates=2, quiet=True)
    assert b["finished"] and b["updates_before"] == 2 and b["updates_after"] == 4
    name = r["run"]
    assert _log(whole / name) == _log(parts / name)
    with open(whole / name / "done.json") as f, open(parts / name / "done.json") as g:
        assert json.load(f)["param_digest"] == json.load(g)["param_digest"]
    # Every run is finished: nothing more to do, and only the small files are kept.
    assert stage1.chunk(SPEC, str(parts), None, "t", quiet=True) is None
    assert sorted(os.listdir(parts / name)) == sorted(stage1.KEEP)
    assert "1 of 1 runs finished" in (parts / "progress.md").read_text()


def test_a_finished_run_is_not_skipped_under_another_spec(tmp_path):
    stage1.chunk(SPEC, str(tmp_path), None, "t", quiet=True)
    longer = dict(SPEC, budget_env_steps=6 * 4 * 8)
    r = stage1.chunk(longer, str(tmp_path), None, "t", quiet=True)
    assert r["updates_before"] == 4 and r["updates_after"] == 6 and r["finished"]
