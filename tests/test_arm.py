import mujoco
import numpy as np

from gauss import arm


def _ik_offsets(m, d, site, home, target, iters=300):
    """Damped least-squares inverse kinematics, joint offsets bounded by 1 rad (the largest the action allows)."""
    q = home.copy()
    jac = np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        e = target - d.site_xpos[site]
        mujoco.mj_jacSite(m, d, jac, None, site)
        q = np.clip(q + 0.5 * jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(3), e), home - 1.0, home + 1.0)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    return q, float(np.linalg.norm(target - d.site_xpos[site]))


def test_dimensions():
    c = arm.ArmEnv()
    assert (c.obs_dim, c.act_dim, c.critic_dim) == (27, 6, 27)
    s = arm.ArmEnv(config={"form": "split"})
    assert (s.obs_dim, s.act_dim, s.critic_dim) == (27 + 6 * 21, 30, 27)
    assert c.reset().shape == (27,) and s.reset().shape == (153,)


def test_every_corner_of_the_target_box_is_reachable():
    m = arm.build_model()
    d = mujoco.MjData(m)
    home = m.key_qpos[0].copy()
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, arm.SITE)
    lo, hi = arm.TARGET_BOX
    for corner in np.array(np.meshgrid(*zip(lo, hi))).T.reshape(-1, 3):
        _, err = _ik_offsets(m, d, site, home, corner)
        assert err < 1e-3, (corner, err)


def test_zero_action_holds_the_home_pose():
    e = arm.ArmEnv(seed=3)
    home_end = None
    for _ in range(50):
        e.step(np.zeros(6))
    d = mujoco.MjData(e.m)
    d.qpos[:] = e.m.key_qpos[0]
    mujoco.mj_forward(e.m, d)
    home_end = d.site_xpos[e.site]
    assert np.abs(e.d.qpos[e.qadr] - e.home).max() < 0.02
    assert np.linalg.norm(e.end_position() - home_end) < 0.01


def test_a_scripted_controller_reaches_the_target_through_the_env():
    """Joint targets from inverse kinematics, sent as actions: the end settles within 1 cm (the task is feasible)."""
    e = arm.ArmEnv(seed=1)
    d = mujoco.MjData(e.m)
    q, _ = _ik_offsets(e.m, d, e.site, e.home, e.target)
    a = (q[e.qadr] - e.home) / e.cfg["action_scale"]
    for _ in range(75):  # 1.5 s, within the first target's 2 s
        _, _, _, info = e.step(a)
    assert info["pos_err"] < 0.01, info


def test_same_seed_same_run_and_exact_resume():
    for cfg in ({}, {"form": "split", "msg_loss": 0.2, "msg_jitter": 2}):
        a, b = arm.ArmEnv(5, 2, cfg), arm.ArmEnv(5, 2, cfg)
        rng = np.random.default_rng(0)
        acts = rng.normal(0, 1, (300, a.act_dim))
        for x in acts[:120]:
            oa, ra, *_ = a.step(x)
            ob, rb, *_ = b.step(x)
            assert np.array_equal(oa, ob) and ra == rb
        state = a.get_state()
        c = arm.ArmEnv(9, 9, cfg)  # another seed, then restored
        c.set_state(state)
        assert np.array_equal(a._obs(), c._obs())  # what a resumed run sees first (gauss.vecenv's "obs")
        for x in acts[120:]:  # crosses an episode end (200 steps) and target resamples
            oa, ra, da, _ = a.step(x)
            oc, rc, dc, _ = c.step(x)
            assert np.array_equal(oa, oc) and ra == rc and da == dc


def test_split_observation_matches_the_central_one_and_messages_arrive_one_step_later():
    c, s = arm.ArmEnv(4, 0), arm.ArmEnv(4, 0, {"form": "split"})
    oc, os_ = c.reset(), s.reset()
    assert np.array_equal(oc, os_[:27])
    act = np.zeros(30)
    act[2 * arm.JOINT_ACT + 1:3 * arm.JOINT_ACT] = [0.1, 0.2, 0.3, 0.4]  # joint 2 sends these
    os_, *_ = s.step(act)
    oc, *_ = c.step(np.zeros(6))
    assert np.allclose(oc, os_[:27])
    joints = os_[27:].reshape(6, arm.JOINT_OBS)
    for i in range(6):
        own = np.concatenate([[os_[i], os_[6 + i], os_[12 + i], os_[18 + i]], os_[24:27]])
        assert np.array_equal(joints[i, :7], own)
        assert joints[i, 7 + i] == 1.0
    assert not joints[:, 13:].any()  # nothing has arrived after the first step
    os_, *_ = s.step(np.zeros(30))
    joints = os_[27:].reshape(6, arm.JOINT_OBS)
    assert np.allclose(joints[1, 17:21], [0.1, 0.2, 0.3, 0.4])  # joint 1 hears joint 2 (towards the end)
    assert np.allclose(joints[3, 13:17], [0.1, 0.2, 0.3, 0.4])  # joint 3 hears joint 2 (towards the base)
    assert not joints[0, 13:].any() and not joints[5, 13:].any()


def test_payload_adds_its_mass_at_the_end():
    m0, m1 = arm.build_model(), arm.build_model(1.0)
    assert np.isclose(m1.body_mass.sum() - m0.body_mass.sum(), 1.0)
    sag = []
    for kg in (0.0, 1.0):
        e = arm.ArmEnv(seed=0, config={"payload_kg": kg, "init_joint_noise": 0.0})
        for _ in range(50):
            e.step(np.zeros(6))
        sag.append(e.end_position()[2])
    assert sag[1] < sag[0]
