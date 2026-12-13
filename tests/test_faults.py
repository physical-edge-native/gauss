"""Faults for evaluation (#66, H4 and H6): off by default, applied from their start step, and the same for both forms.
Written by an AI assistant."""
import numpy as np
import pytest

from gauss.env import LEGS, WalkEnv
from gauss.train import env_config


def _env(form, **extra):
    return WalkEnv("erg", config=env_config("erg", form=form, obs_foot_contact=True, base_gait=True, **extra))


@pytest.mark.parametrize("form", ["central", "split"])
def test_off_by_default(form):
    a, b = _env(form), _env(form)
    b.stop_fault = b.sensor_fault = None
    oa, ob = a.reset(), b.reset()
    rng = np.random.default_rng(0)
    for _ in range(30):
        act = rng.normal(0, 0.3, a.act_dim)
        oa, *_ = a.step(act)
        ob, *_ = b.step(act)
    np.testing.assert_array_equal(oa, ob)


@pytest.mark.parametrize("form", ["central", "split"])
def test_stopped_controller_holds_its_leg(form):
    env = _env(form)
    leg = LEGS.index("FL")
    env.stop_fault = {"leg": leg, "start": 5}
    env.reset()
    rng = np.random.default_rng(1)
    held = None
    for t in range(12):
        env.step(rng.normal(0, 0.3, env.act_dim))
        j = env.leg_act[leg]
        offset = env.d.ctrl[j] - env.stand[j]
        if env.base_gait:
            from gauss import gait
            offset -= gait.offsets((env.t - 1) * env.dt, LEGS)[leg]
        if t == 5:
            held = offset.copy()
        elif t > 5:
            np.testing.assert_allclose(offset, held, atol=1e-12)


@pytest.mark.parametrize("form", ["central", "split"])
def test_frozen_sensors(form):
    env = _env(form)
    leg = LEGS.index("FL")
    env.sensor_fault = {"leg": leg, "start": 5, "mode": "freeze", "sigma": (0, 0, 0)}
    env.reset()
    nu = env.nu
    j = env.leg_act[leg]
    seen = []
    rng = np.random.default_rng(2)
    for _ in range(12):
        obs, *_ = env.step(rng.normal(0, 0.3, env.act_dim))
        q = obs[11:11 + nu]  # whole-body observation: ang vel (3), gravity (3), command (3), clock (2), q
        seen.append((env.t, q[j].copy(), q[np.setdiff1d(np.arange(nu), j)].copy()))
    frozen = [x for x in seen if x[0] >= 5]
    for t, qj, rest in frozen[1:]:
        np.testing.assert_array_equal(qj, frozen[0][1])
    assert not np.array_equal(frozen[-1][2], frozen[0][2])  # the other legs' sensors still change
