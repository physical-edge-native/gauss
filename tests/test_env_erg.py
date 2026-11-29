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


@pytest.mark.parametrize("robot", ["erg", "a2", "go2"])
def test_joint_loads_are_observed_within_limits(robot):
    env = WalkEnv(robot, seed=2)
    obs = env.reset()
    for _ in range(25):  # 0.5 s standing
        obs = env.step(np.zeros(env.act_dim))[0]
    load = obs[9 + 2 * env.nu: 9 + 3 * env.nu]
    assert np.all(np.abs(load) <= 1.0)
    assert np.abs(load).max() > 0.01  # the legs carry the body


@pytest.mark.parametrize("robot", ["erg", "a2", "go2"])
def test_joint_load_matches_mujoco_force_for_the_current_state(robot):
    import mujoco

    env = WalkEnv(robot, seed=4)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(10):
        env.step(rng.normal(0.0, 0.3, env.act_dim))
    mujoco.mj_forward(env.m, env.d)  # actuator_force for the current state and command
    np.testing.assert_allclose(env._actuator_force(), env.d.actuator_force, rtol=1e-9, atol=1e-9)
