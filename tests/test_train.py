"""A few PPO updates on a handful of envs: the same seed gives bit-identical training, another seed does
not, and stopping and resuming from a checkpoint continues exactly. Learning itself is checked by longer
runs recorded outside CI."""
import json

import pytest

torch = pytest.importorskip("torch")

from gauss import evaluate, train  # noqa: E402

SMALL = ["--robot", "a2", "--num-envs", "4", "--workers", "2", "--steps-per-env", "8", "--threads", "1", "--quiet"]


def _run(out, seed, updates, *extra):
    return train.main(["--out", str(out), "--seed", str(seed), "--updates", str(updates), *SMALL, *extra])


def _log(out):
    keys = ("loss_pi", "loss_v", "entropy", "kl", "mean_step_reward", "param_digest")
    with open(out / "log.jsonl") as f:
        return [{k: rec[k] for k in keys} for rec in map(json.loads, f)]


def test_same_seed_same_training_and_resume(tmp_path):
    a = _run(tmp_path / "a", 0, 2)
    b = _run(tmp_path / "b", 0, 2)
    c = _run(tmp_path / "c", 1, 2)
    assert a == b and _log(tmp_path / "a") == _log(tmp_path / "b")
    assert a != c

    straight = _run(tmp_path / "straight", 0, 3)
    _run(tmp_path / "resumed", 0, 2)
    resumed = _run(tmp_path / "resumed", 0, 3, "--resume")
    assert straight == resumed
    assert _log(tmp_path / "straight") == _log(tmp_path / "resumed")

    config = json.loads((tmp_path / "a" / "config.json").read_text())
    assert config["machine"]["threads"] and config["torch"] == torch.__version__
    rec = json.loads((tmp_path / "a" / "log.jsonl").read_text().splitlines()[-1])
    assert rec["env_steps"] == 2 * 4 * 8 and rec["cpu_s"] > 0 and "reward_terms_per_step" in rec


def test_evaluate_runs(tmp_path):
    _run(tmp_path / "a", 0, 1)
    res = evaluate.evaluate(str(tmp_path / "a" / "last.pt"), seconds=2.0)
    assert len(res["commands"]) == len(evaluate.COMMANDS)
    assert res["falls_per_minute"] >= 0 and res["lin_vel_err"] is not None


def test_training_on_ergs_robot_uses_ergs_task(tmp_path):
    """Training on erg's robot starts and records erg's own settings (its command ranges), not CONFIG's alone."""
    _run(tmp_path / "erg", 0, 1, "--robot", "erg")
    with open(tmp_path / "erg" / "config.json") as f:
        env = json.load(f)["env"]
    assert env["command_ranges"]["vx"] == [-0.23, 0.23]
    assert train.env_config("a2") == train.CONFIG


def test_max_noise_std_bounds_every_std(tmp_path):
    """--max-noise-std (#76) keeps every action std at or below the bound; without it the run is unchanged."""
    _run(tmp_path / "a", 0, 2, "--max-noise-std", "0.5")
    s = torch.load(tmp_path / "a" / "last.pt", weights_only=False)
    assert s["hp"]["max_noise_std"] == 0.5
    assert float(s["model"]["log_std"].exp().max()) <= 0.5 + 1e-6
    assert train.PPO["max_noise_std"] is None


ARM = ["--robot", "ur5e", "--num-envs", "4", "--workers", "2", "--steps-per-env", "8", "--threads", "1", "--quiet"]


@pytest.mark.parametrize("form", ["central", "split"])
def test_arm_training_is_deterministic_and_resumes_exactly(tmp_path, form):
    def run(out, seed, updates, *extra):
        return train.main(["--out", str(tmp_path / out), "--seed", str(seed), "--updates", str(updates), "--form", form,
                           *ARM, *extra])

    assert run("a", 0, 2) == run("b", 0, 2) != run("c", 1, 2)
    straight = run("straight", 0, 3)
    run("resumed", 0, 2)
    assert run("resumed", 0, 3, "--resume") == straight
    config = json.loads((tmp_path / "a" / "config.json").read_text())
    assert config["robot"] == "ur5e" and config["env"]["form"] == form
    assert config["computation"]["controllers"] == (6 if form == "split" else 1)
    rec = json.loads((tmp_path / "a" / "log.jsonl").read_text().splitlines()[-1])
    assert "pos_err" in rec and "pos_err_settled" in rec and "lin_vel_err" not in rec
    assert set(rec["reward_terms_per_step"]) == set(json.loads(json.dumps(config["reward_weights"])))


def test_arm_refuses_the_legged_options(tmp_path):
    with pytest.raises(SystemExit, match="--base-gait"):
        train.main(["--out", str(tmp_path / "x"), "--updates", "1", *ARM, "--base-gait"])
