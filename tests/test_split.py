"""The neighbours-only split form: messages arrive one control step after they are sent, message loss and delay are
reproducible from a seed and are restored exactly with the env's state, training is bit-identical for the same seed
and resumes exactly, and a split checkpoint can be evaluated."""
import numpy as np
import pytest

from gauss import sim
from gauss.env import LEG_ACT, LEG_JOINTS, LEG_OBS, N_LEGS, NEIGHBOURS, WalkEnv

FAULTY = {"form": "split", "msg_loss": 0.3, "msg_delay": 1, "msg_jitter": 1}


@pytest.fixture(scope="module")
def model():
    return sim.build_model("a2")


def _actions(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0.0, 0.5, N_LEGS * LEG_ACT) for _ in range(n)]


def _inboxes(env, actions):
    out = []
    for a in actions:
        obs = env.step(a)[0]
        out.append(obs[env.critic_dim:].reshape(N_LEGS, LEG_OBS)[:, -10:].copy())
    return np.array(out)


def test_messages_arrive_one_step_later(model):
    env = WalkEnv("a2", 0, 0, {"form": "split"}, model=model)
    assert env.obs_dim == env.critic_dim + N_LEGS * LEG_OBS and env.critic_dim == 61
    acts = _actions(6)
    got = _inboxes(env, acts)
    assert not got[0].any()  # nothing has arrived after the first step
    for t in range(1, len(acts)):
        sent = np.clip(acts[t - 1].reshape(N_LEGS, LEG_ACT)[:, LEG_JOINTS:], -1.0, 1.0)
        for leg in range(N_LEGS):
            for slot in range(2):
                np.testing.assert_array_equal(got[t, leg, slot * 5 + 1:slot * 5 + 5], sent[NEIGHBOURS[leg, slot]])


def test_message_loss_and_delay_reproducible(model):
    acts = _actions(40)
    a = _inboxes(WalkEnv("a2", 0, 0, FAULTY, model=model), acts)
    b = _inboxes(WalkEnv("a2", 0, 0, FAULTY, model=model), acts)
    c = _inboxes(WalkEnv("a2", 1, 0, FAULTY, model=model), acts)
    ideal = _inboxes(WalkEnv("a2", 0, 0, {"form": "split"}, model=model), acts)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c) and not np.array_equal(a, ideal)

    # Saving and restoring the state (messages in flight, the network's generator) continues exactly.
    env = WalkEnv("a2", 0, 0, FAULTY, model=model)
    _inboxes(env, acts[:20])
    state = env.get_state()
    rest = _inboxes(env, acts[20:])
    other = WalkEnv("a2", 5, 3, FAULTY, model=model)
    other.set_state(state)
    np.testing.assert_array_equal(_inboxes(other, acts[20:]), rest)


def test_central_foot_contact_option(model):
    plain = WalkEnv("a2", 0, 0, model=model)
    with_contact = WalkEnv("a2", 0, 0, {"obs_foot_contact": True}, model=model)
    o1, o2 = plain._obs(), with_contact._obs()
    assert o1.shape == (57,) and o2.shape == (61,)
    np.testing.assert_array_equal(o1, o2[:57])


torch = pytest.importorskip("torch")

from gauss import evaluate, train  # noqa: E402

SMALL = ["--robot", "a2", "--num-envs", "4", "--workers", "2", "--steps-per-env", "8", "--threads", "1", "--quiet",
         "--form", "split", "--hidden", "16,16", "--msg-loss", "0.2", "--msg-delay", "1", "--msg-jitter", "1"]


def _run(out, seed, updates, *extra):
    return train.main(["--out", str(out), "--seed", str(seed), "--updates", str(updates), *SMALL, *extra])


def test_split_training_same_seed_and_resume(tmp_path):
    import json

    a = _run(tmp_path / "a", 0, 2)
    b = _run(tmp_path / "b", 0, 2)
    assert a == b and (tmp_path / "a" / "log.jsonl").read_text().count("param_digest") == 2
    logs = [[json.loads(x)["param_digest"] for x in (tmp_path / n / "log.jsonl").read_text().splitlines()]
            for n in ("a", "b")]
    assert logs[0] == logs[1]

    straight = _run(tmp_path / "straight", 0, 3)
    _run(tmp_path / "resumed", 0, 2)
    assert _run(tmp_path / "resumed", 0, 3, "--resume") == straight

    config = json.loads((tmp_path / "a" / "config.json").read_text())
    comp = config["computation"]
    assert config["form"] == "split" and comp["controllers"] == N_LEGS
    assert comp["per_controller"]["layers"] == [LEG_OBS, 16, 16, LEG_ACT]
    assert comp["per_controller"]["params"] == sum(p.numel() for p in train.make_model(
        "split", 0, 0, 49, [16, 16], [8], 1.0).actor.parameters())

    res = evaluate.evaluate(str(tmp_path / "a" / "last.pt"), seconds=1.5)
    assert res["form"] == "split" and len(res["commands"]) == len(evaluate.COMMANDS)
    assert res["lin_vel_err"] is not None


def test_message_noise_starts_small_and_has_no_entropy_bonus():
    """#28: the message values' std starts at msg_init_noise_std and they are left out of the entropy bonus."""
    ac = train.make_model("split", 0, 0, 10, [8, 8], [8], 1.0, train.PPO["msg_init_noise_std"])
    std = ac.log_std.detach().exp()
    assert torch.allclose(std[:LEG_JOINTS], torch.ones(LEG_JOINTS))
    assert torch.allclose(std[LEG_JOINTS:], torch.full((LEG_ACT - LEG_JOINTS,), train.PPO["msg_init_noise_std"]))
    assert train.PPO["msg_in_entropy"] is False


def test_ppo_overrides_for_diagnostic_runs(tmp_path):
    """#25: --entropy-coef, --lr, --schedule and --init-noise-std given at their defaults change nothing, and given
    other values they reach the run's settings and its first noise."""
    import json

    default = _run(tmp_path / "default", 0, 2)
    p = train.PPO
    same = _run(tmp_path / "same", 0, 2, "--entropy-coef", str(p["entropy_coef"]), "--lr", str(p["lr"]),
                "--schedule", p["schedule"], "--init-noise-std", str(p["init_noise_std"]))
    assert same == default
    _run(tmp_path / "diag", 0, 1, "--entropy-coef", "0", "--lr", "3e-4", "--schedule", "fixed",
         "--init-noise-std", "0.5")
    hp = torch.load(tmp_path / "diag" / "last.pt", weights_only=False)["hp"]
    assert (hp["entropy_coef"], hp["lr"], hp["schedule"], hp["init_noise_std"]) == (0.0, 3e-4, "fixed", 0.5)
    rec = json.loads((tmp_path / "diag" / "log.jsonl").read_text().splitlines()[0])
    assert rec["lr"] == 3e-4 and 0.4 < rec["std_joints"] < 0.6


def test_messages_same_step_diagnostic(model):
    """#25, diagnostic only: with msg_same_step a step's learned values are in the neighbours' observation after
    that same step."""
    env = WalkEnv("a2", 0, 0, {"form": "split", "msg_same_step": True}, model=model)
    acts = _actions(4)
    got = _inboxes(env, acts)
    for t in range(len(acts)):
        sent = np.clip(acts[t].reshape(N_LEGS, LEG_ACT)[:, LEG_JOINTS:], -1.0, 1.0)
        for leg in range(N_LEGS):
            for slot in range(2):
                np.testing.assert_array_equal(got[t, leg, slot * 5 + 1:slot * 5 + 5], sent[NEIGHBOURS[leg, slot]])


def test_reward_weight_override(tmp_path):
    """#25, diagnostic only: --reward-weight at its default changes nothing; another value reaches the env and the
    checkpoint, and a run resumes only with the same weights."""
    w = train.REWARD_WEIGHTS["feet_air_time"]
    assert _run(tmp_path / "same", 0, 2, "--reward-weight", f"feet_air_time={w}") == _run(tmp_path / "default", 0, 2)
    _run(tmp_path / "zero", 0, 1, "--reward-weight", "feet_air_time=0")
    s = torch.load(tmp_path / "zero" / "last.pt", weights_only=False)
    assert s["reward_weights"]["feet_air_time"] == 0.0
    with pytest.raises(SystemExit):
        _run(tmp_path / "zero", 0, 2, "--resume")
    with pytest.raises(SystemExit):
        _run(tmp_path / "bad", 0, 1, "--reward-weight", "no_such_term=1")


def test_command_obs_scale_override(tmp_path):
    """#25, diagnostic only: --command-obs-scale changes the command's scales in the observation."""
    import json

    _run(tmp_path / "big", 0, 1, "--command-obs-scale", "8,8,0.25")
    env = json.loads((tmp_path / "big" / "config.json").read_text())["env"]
    assert list(env["obs_scales"]["command"]) == [8.0, 8.0, 0.25]
    default = train.CONFIG["obs_scales"]["command"]
    same = _run(tmp_path / "same", 0, 2, "--command-obs-scale", ",".join(str(x) for x in default))
    assert same == _run(tmp_path / "default", 0, 2)


def test_gait_clock_diagnostic(model, tmp_path):
    """#25, diagnostic only: gait_clock_period adds (sin, cos) of a shared clock to the whole-body observation and to
    every leg's observation; without it the observation is unchanged."""
    plain = WalkEnv("a2", 0, 0, {"form": "split"}, model=model)
    env = WalkEnv("a2", 0, 0, {"form": "split", "gait_clock_period": 0.4}, model=model)
    assert env.critic_dim == plain.critic_dim + 2 and env.obs_dim == plain.obs_dim + 2 + N_LEGS * 2
    obs = env.step(np.zeros(env.act_dim))[0]
    ph = 2 * np.pi * env.dt / 0.4
    leg_obs = LEG_OBS + 2
    np.testing.assert_allclose(obs[9:11], [np.sin(ph), np.cos(ph)])  # after angular velocity, gravity and command
    legs = obs[env.critic_dim:].reshape(N_LEGS, leg_obs)
    at = 4 * LEG_JOINTS + 1 + 9  # after the leg's own joints, foot contact, angular velocity, gravity and command
    for leg in legs:
        np.testing.assert_allclose(leg[at:at + 2], [np.sin(ph), np.cos(ph)])
    ac = train.make_model("split", env.obs_dim, env.act_dim, env.critic_dim, [8, 8], [8], 1.0, 0.1)
    assert ac.actor[0].in_features == leg_obs
    _run(tmp_path / "clock", 0, 1, "--gait-clock-period", "0.4")
