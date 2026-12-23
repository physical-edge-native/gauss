"""The base gait of the control effect study (#66): it is erg's (erg.gait at 7c2f070), the same for both forms, off
unless asked for, and counted as a classical part. Written by an AI assistant."""
import numpy as np
import pytest

from gauss import gait, sim
from gauss.env import LEGS, WalkEnv
from gauss.train import computation, env_config

# erg.gait.leg_targets(s, 0.0) at erg 7c2f070, computed with erg's own code (abduction, hip flexion, knee; rad).
ERG_TARGETS = {0.25: (0.0, 0.8504476094685183, -1.5371584045999214),
               0.6: (0.0, 0.9068065729194671, -1.6385432779573328),
               0.75: (0.0, 0.9452243120744762, -1.706847231077345),
               0.9: (0.0, 0.9068065729194671, -1.6385432779573328)}


def test_same_as_ergs_base_gait():
    assert (gait.STAND_FLEX, gait.STAND_KNEE) == sim.STAND_POSE["erg"][1:]
    stand = np.array(sim.STAND_POSE["erg"])
    for s, target in ERG_TARGETS.items():
        np.testing.assert_allclose(stand + gait.leg_offsets(s), target, rtol=0, atol=1e-12)
    # Diagonal pairs move together, half a period apart.
    o = gait.offsets(0.75 * gait.PERIOD, LEGS)
    assert (o[LEGS.index("FL")] == o[LEGS.index("RR")]).all() and (o[LEGS.index("FR")] == o[LEGS.index("RL")]).all()
    assert o[LEGS.index("FL")][2] != 0 and (o[LEGS.index("FR")] == 0).all()


@pytest.mark.parametrize("form", ["central", "split"])
def test_off_by_default_and_same_for_both_forms(form):
    plain = WalkEnv("erg", config=env_config("erg", form=form, obs_foot_contact=True))
    based = WalkEnv("erg", config=env_config("erg", form=form, obs_foot_contact=True, base_gait=True))
    assert not plain.base_gait and plain.clock_period is None
    assert based.clock_period == gait.PERIOD and based.obs_dim > plain.obs_dim
    for env in (plain, based):
        env.reset()
        for _ in range(int(0.6 * gait.PERIOD / env.dt)):  # into the first legs' air half
            t = env.t * env.dt
            env.step(np.zeros(env.act_dim))
            expected = env.stand.copy()
            if env is based:
                expected[env.leg_act] += gait.offsets(t, LEGS)
            np.testing.assert_array_equal(env.d.ctrl, expected)
    assert not np.array_equal(plain.d.ctrl, based.d.ctrl)


def test_counted_as_a_classical_part():
    central = computation("central", 61, 12, 61, [256, 128, 64], [256, 128, 64], base_gait=True)
    split = computation("split", 205, 28, 61, [16, 16], [256, 128, 64], base_gait=True)
    assert "classical" not in computation("central", 61, 12, 61, [256, 128, 64], [256, 128, 64])
    assert central["classical"]["base_gait"]["robot"] == split["classical"]["base_gait"]["robot"]
    assert central["classical"]["base_gait"]["per_controller"]["multiplications"] == 4 * 8
    assert split["classical"]["base_gait"]["per_controller"]["multiplications"] == 8


def test_go2_gait_is_ergs_scaled():
    """#95: Go2's base gait starts from Go2's standing pose and is erg's pattern at Go2's size."""
    np.testing.assert_allclose(gait.stand_angles("go2"), sim.STAND_POSE["go2"][1:], rtol=0, atol=1e-12)
    scale = 0.244 / 0.151
    assert gait.period("go2") == pytest.approx(gait.PERIOD * scale ** 0.5)
    assert gait.GAITS["go2"]["step_height"] == pytest.approx(gait.STEP_HEIGHT * scale)
    # On the ground half the legs stay at the standing pose; in the air the foot rises by the step height.
    assert gait.leg_offsets(0.25, "go2") == (0.0, 0.0, 0.0)
    g = gait.GAITS["go2"]
    stand = np.array(sim.STAND_POSE["go2"])
    _, flex, knee = stand + gait.leg_offsets(0.75, "go2")
    x, z = gait.foot_position(flex, knee, g["thigh"], g["shank"])
    assert x == pytest.approx(g["foot_x"], abs=1e-12)
    assert z == pytest.approx(-g["stand_depth"] + g["step_height"], abs=1e-12)
    # erg's gait is unchanged by the default robot argument.
    assert gait.offsets(0.3, LEGS).tolist() == gait.offsets(0.3, LEGS, "erg").tolist()


@pytest.mark.parametrize("form", ["central", "split"])
def test_go2_env_adds_its_gait(form):
    env = WalkEnv("go2", config=env_config("go2", form=form, obs_foot_contact=True, base_gait=True))
    assert env.clock_period == gait.period("go2")
    env.reset()
    for _ in range(int(0.6 * gait.period("go2") / env.dt)):
        t = env.t * env.dt
        env.step(np.zeros(env.act_dim))
        expected = env.stand.copy()
        expected[env.leg_act] += gait.offsets(t, LEGS, "go2")
        np.testing.assert_array_equal(env.d.ctrl, expected)
    assert np.abs(env.d.ctrl - env.stand).max() > 0
