"""The walking task on erg's robot (body layout L1, fetched at a pinned commit): both forms build with erg's leg and
foot names mapped onto gauss's leg order, use erg's command ranges, stand with zero action, and are deterministic."""
import numpy as np
import pytest

from gauss import sim
from gauss.env import LEG_ACT, LEGS, N_LEGS, WalkEnv


@pytest.fixture(scope="module")
def model():
    return sim.build_model("erg")


@pytest.mark.parametrize("form", ["central", "split"])
def test_legs_and_feet_are_found(model, form):
    env = WalkEnv("erg", seed=0, config={"form": form}, model=model)
    assert len(env.foot_geoms) == N_LEGS
    names = [model.joint(model.actuator_trnid[i, 0]).name for i in env.leg_act[:, 0]]
    assert [n.split("_")[0] for n in names] == ["FL", "FR", "HR", "HL"]  # LEGS order, erg's hind legs are H
    assert len(LEGS) == N_LEGS
    assert env.cfg["command_ranges"]["vx"] == (-0.23, 0.23)


def test_stands_with_zero_action(model):
    env = WalkEnv("erg", seed=1, model=model)
    env.reset()
    for _ in range(100):  # 2 s
        _, _, done, info = env.step(np.zeros(env.act_dim))
        assert not done, info


def test_same_seed_gives_identical_observations(model):
    def run(seed):
        env = WalkEnv("erg", seed=seed, config={"form": "split"}, model=model)
        rng = np.random.default_rng(0)
        out = [env.reset()]
        for _ in range(50):
            out.append(env.step(rng.normal(0.0, 0.3, N_LEGS * LEG_ACT))[0])
        return np.array(out)

    a, b, c = run(3), run(3), run(4)
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() != c.tobytes()


def test_most_of_ergs_linear_commands_are_kept():
    """The small-command threshold is scaled to erg's ranges, so most drawn commands are not set to zero."""
    env = WalkEnv("erg", 0, 0)
    assert env.cfg["small_command_to_zero"] == pytest.approx(0.046)
    kept = 0
    for _ in range(2000):
        env._sample_command()
        kept += bool(np.any(env.command[0:2] != 0.0))
    assert kept / 2000 > 0.7


def test_evaluation_commands_lie_within_each_robots_ranges():
    from gauss import evaluate
    for robot in ("erg", "a2"):
        cfg = WalkEnv(robot, 0, 0).cfg
        for cmd in evaluate.commands_for(cfg):
            for c, k in zip(cmd, ("vx", "vy", "yaw")):
                lo, hi = cfg["command_ranges"][k]
                assert lo <= c <= hi
    assert evaluate.commands_for(WalkEnv("a2", 0, 0).cfg) == [tuple(map(float, c)) for c in evaluate.COMMANDS]
