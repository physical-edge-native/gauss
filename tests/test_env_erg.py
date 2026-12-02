"""The walking task on erg's robot (body layout L1, fetched at a pinned commit): both forms build with erg's leg and
foot names mapped onto gauss's leg order, use erg's command ranges, stand with zero action, and are deterministic."""
import mujoco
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


def test_tracking_widths_scale_with_each_robots_command_range():
    """Standing still at the largest command earns exp(-4) of the linear and exp(-1) of the yaw tracking term on
    every robot; A2 and Go2 keep the widths 0.25 exactly."""
    for robot in ("a2", "go2"):
        cfg = WalkEnv(robot, 0, 0).cfg
        assert cfg["tracking_sigma"] == 0.25 and cfg["tracking_sigma_yaw"] == 0.25
    for robot in ("a2", "go2", "erg"):
        cfg = WalkEnv(robot, 0, 0).cfg
        vx, yaw = cfg["command_ranges"]["vx"][1], cfg["command_ranges"]["yaw"][1]
        assert vx ** 2 / cfg["tracking_sigma"] == pytest.approx(4.0)
        assert yaw ** 2 / cfg["tracking_sigma_yaw"] == pytest.approx(1.0)
    cfg = WalkEnv("erg", 0, 0).cfg
    assert cfg["tracking_sigma"] == pytest.approx(0.25 * 0.23 ** 2)
    assert cfg["tracking_sigma_yaw"] == pytest.approx(0.64)


def test_air_time_target_scales_with_each_robots_time_unit():
    """The feet-air-time target is 0.5 s x t0 / t0(A2), t0 = sqrt(h / g); A2 keeps 0.5 s exactly, and the tabled hip
    heights match the models' settled standing pose to 1 mm."""
    from gauss.env import HIP_HEIGHT
    assert WalkEnv("a2", 0, 0).cfg["feet_air_time_target"] == 0.5
    for robot in ("a2", "go2", "erg"):
        env = WalkEnv(robot, 0, 0)
        d = env.d
        d.qpos[:] = env.qpos0
        d.qvel[:] = 0.0
        mujoco.mj_forward(env.m, d)
        thighs = [b for b in range(env.m.nbody) if env.m.body(b).name.endswith("thigh")]
        assert len(thighs) == 4
        assert float(np.mean(d.xpos[thighs, 2])) == pytest.approx(HIP_HEIGHT[robot], abs=1e-3)
        t0, t0_a2 = np.sqrt(HIP_HEIGHT[robot] / 9.81), np.sqrt(HIP_HEIGHT["a2"] / 9.81)
        assert env.cfg["feet_air_time_target"] == pytest.approx(0.5 * t0 / t0_a2)
    assert WalkEnv("erg", 0, 0).cfg["feet_air_time_target"] == pytest.approx(0.30, abs=0.005)
    assert WalkEnv("go2", 0, 0).cfg["feet_air_time_target"] == pytest.approx(0.385, abs=0.005)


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


def test_joint_load_matches_mujoco_force_when_targets_leave_ergs_control_range():
    """erg's servos have a control range; MuJoCo clips the target to it before computing the force, and so must the
    observed load. Each joint is placed just inside its range and given a target just outside it, so the force is
    not saturated and an unclipped computation would differ."""
    import mujoco

    env = WalkEnv("erg", seed=5)
    env.reset()
    lo, hi = env.m.actuator_ctrlrange[:, 0], env.m.actuator_ctrlrange[:, 1]
    env.d.qpos[env.qadr] = hi - 0.02
    env.d.qvel[:] = 0.0
    env.d.ctrl[:] = hi + 0.05
    mujoco.mj_forward(env.m, env.d)
    f = env.d.actuator_force.copy()
    assert np.all(np.abs(f) < 0.99 * env.force_limit)  # not saturated
    np.testing.assert_allclose(env._actuator_force(), f, rtol=1e-9, atol=1e-9)
