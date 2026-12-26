"""Reaching a commanded position with the end of a robot arm, for the central form (one policy sees every sensor)
and the split form per joint (one controller per joint, exchanging messages with its neighbours along the chain).

Stage 4 (#105): the Universal Robots UR5e from MuJoCo Menagerie (``gauss.models``), 6 joints, fixed base, the model's
own position servos used as they are (as for erg's robot), physics 2 ms, control 20 ms = 50 Hz.

Task: a target position for the end of the arm (the model's ``attachment_site``) is drawn uniformly from a fixed box
in the world frame (TARGET_BOX), at every reset and every ``command_resample_s``. Position only; orientation is not
commanded. A payload (a point mass at the end of the arm, ``payload_kg``) is for evaluation only.

Observation of the central form (27):
    joint positions - home pose (6), joint velocities * 0.1 (6), joint loads (6): actuator force / the actuator's
    force limit, previous action (6), the end's position error, target - end, in the world frame, * 1/0.2 m (3)
Action (6): joint-target offsets from the home pose, target = home + action_scale * action.

Split form (config "form": "split"): joint i's neighbours are joints i - 1 (towards the base) and i + 1 (towards the
end); the first and last joints have one neighbour each. The observation is the central observation (for the critic,
used only in training) followed by the six joints' own observations (JOINT_OBS values each):
    own joint position - home (1), own joint velocity * 0.1 (1), own joint load (1), own previous action (1),
    the end's position error as above (3), joint identifier (one-hot, 6),
    message from the neighbour towards the base (MSG_LEARNED), message from the neighbour towards the end (MSG_LEARNED)
A missing neighbour's slot stays zero. The end's position error is given to every joint, as the base's sensors and
the command are given to every leg of a quadruped (gauss.env). The action is the six joints' actions in chain order,
each 1 joint-target offset and MSG_LEARNED learned values that the joint sends, clipped to [-msg_clip, msg_clip].
Messages follow gauss.env's rules: sent at control step t, they arrive at step t + 1 + extra delay; each directed
message is lost with probability msg_loss; the extra delay is msg_delay + a uniform integer in 0..msg_jitter; both
drawn from the env's own network generator, seeded by (seed, env_id, 1). The receiver keeps the newest message
from each neighbour.

Reward per step: each term is weight * value * dt; the total is clipped at 0 from below, as in gauss.env.
There are no falls and no early termination; every episode lasts ``episode_s``.

Deterministic: each env draws everything from its own numpy Generator seeded by (seed, env_id).
"""
from __future__ import annotations

import mujoco
import numpy as np

from . import models, sim

ROBOT = "ur5e"
SITE = "attachment_site"  # the end of the arm, where a tool or payload is mounted
END_BODY = "wrist_3_link"
N_JOINTS = 6
MSG_LEARNED = 4
JOINT_OBS = 4 + 3 + N_JOINTS + 2 * MSG_LEARNED  # 21
JOINT_ACT = 1 + MSG_LEARNED  # 5
# Values in each step's info, gathered by gauss.vecenv. since_target: control steps since the current target was set
# (1 to command_resample_s / dt); the error is the one after this step, still against that target.
INFO_KEYS = ("pos_err", "fell", "time_out", "ep_len", "ep_return", "since_target")
SETTLED_S = 1.0  # gauss.train reports the error averaged over steps at least this long after a new target
# Every target lies in this box (world frame, m): about +-0.2 m (x, y) and +-0.15 m (z) around the end's home position
# (-0.134, 0.492, 0.488). Every corner is reachable with joint offsets of at most 1 rad from the home pose
# (tests/test_arm.py), the largest offset the action allows (action_scale * action_clip).
TARGET_BOX = np.array([[-0.33, 0.29, 0.34], [0.07, 0.69, 0.64]])

CONFIG = {
    "episode_s": 4.0,
    "command_resample_s": 2.0,
    "action_scale": 0.25,  # rad
    "action_clip": 4.0,  # in action units (= 1 rad)
    "obs_scales": {"dof_vel": 0.1, "pos_err": 1.0 / 0.2},
    "init_joint_noise": 0.1,  # rad, uniform
    "tracking_sigma": 0.01,  # m^2: exp(-|error|^2 / sigma), so 0.1 m of error earns exp(-1)
    "payload_kg": 0.0,  # evaluation only: a point mass at the end of the arm
    "form": "central",  # or "split"
    "msg_loss": 0.0,
    "msg_delay": 0,
    "msg_jitter": 0,
    "msg_clip": 1.0,
}
REWARD_WEIGHTS = {
    "tracking_pos": 1.0,
    "dof_vel": -1e-3,
    "dof_acc": -2.5e-7,
    "torques": -1e-5,
    "action_rate": -0.01,
}


def build_model(payload_kg: float = 0.0) -> mujoco.MjModel:
    """The UR5e with gauss's physics step; with ``payload_kg`` > 0, a point mass at the end of the arm."""
    spec = mujoco.MjSpec.from_file(str(models.xml_path(ROBOT)))
    spec.option.timestep = sim.PHYSICS_TIMESTEP
    if payload_kg > 0.0:
        site = next(s for s in spec.sites if s.name == SITE)
        body = spec.body(END_BODY).add_body(name="payload", pos=site.pos)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0], contype=0, conaffinity=0,
                      mass=payload_kg, rgba=[0.8, 0.2, 0.2, 1])
    return spec.compile()


class ArmEnv:
    def __init__(self, seed: int = 0, env_id: int = 0, config=None, weights=None, model=None):
        self.cfg = {**CONFIG, **(config or {})}
        self.w = dict(REWARD_WEIGHTS, **(weights or {}))
        m = model if model is not None else build_model(self.cfg["payload_kg"])
        self.robot, self.m, self.d = ROBOT, m, mujoco.MjData(m)
        assert m.nu == N_JOINTS and m.nkey >= 1
        self.nstep = int(round(sim.CONTROL_PERIOD / sim.PHYSICS_TIMESTEP))
        self.dt = sim.CONTROL_PERIOD
        self.nu = m.nu
        jids = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[jids].copy()
        self.vadr = m.jnt_dofadr[jids].copy()
        self.home = m.key_qpos[0][self.qadr].copy()
        assert (m.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED).all()
        assert (m.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE).all()
        self.force_limit = m.actuator_forcerange[:, 1].copy()
        assert (self.force_limit > 0).all()
        self.act_gain = m.actuator_gainprm[:, 0].copy()
        self.act_bias = m.actuator_biasprm[:, 0:3].copy()
        self.force_low = m.actuator_forcerange[:, 0].copy()
        limited = m.actuator_ctrllimited.astype(bool)
        self.ctrl_low = np.where(limited, m.actuator_ctrlrange[:, 0], -np.inf)
        self.ctrl_high = np.where(limited, m.actuator_ctrlrange[:, 1], np.inf)
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, SITE)
        self.max_steps = int(round(self.cfg["episode_s"] / self.dt))
        self.resample_every = int(round(self.cfg["command_resample_s"] / self.dt))
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, env_id]))
        self.form = self.cfg["form"]
        assert self.form in ("central", "split"), self.form
        self.split = self.form == "split"
        self.critic_dim = 4 * self.nu + 3
        if self.split:
            self.net_rng = np.random.default_rng(np.random.SeedSequence([seed, env_id, 1]))
            self.joint_id = np.eye(N_JOINTS)
            self.obs_dim = self.critic_dim + N_JOINTS * JOINT_OBS
            self.act_dim = N_JOINTS * JOINT_ACT
        else:
            self.obs_dim = self.critic_dim
            self.act_dim = self.nu
        self.term_sums = {k: 0.0 for k in self.w}
        self.reset()

    # ---- helpers -------------------------------------------------------------------------------------
    def _actuator_force(self) -> np.ndarray:
        """Each servo's force from the state and the command: f = g * ctrl + b0 + b1 * q + b2 * dq, clipped."""
        d = self.d
        ctrl = np.clip(d.ctrl, self.ctrl_low, self.ctrl_high)
        q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
        f = self.act_gain * ctrl + self.act_bias[:, 0] + self.act_bias[:, 1] * q + self.act_bias[:, 2] * dq
        return np.clip(f, self.force_low, self.force_limit)

    def end_position(self) -> np.ndarray:
        return self.d.site_xpos[self.site].copy()

    def _sample_target(self) -> None:
        self.target = self.rng.uniform(TARGET_BOX[0], TARGET_BOX[1])

    def _obs(self) -> np.ndarray:
        d, s = self.d, self.cfg["obs_scales"]
        q = d.qpos[self.qadr] - self.home
        dq = d.qvel[self.vadr] * s["dof_vel"]
        load = self._actuator_force() / self.force_limit
        err = (self.target - self.end_position()) * s["pos_err"]
        whole = np.concatenate([q, dq, load, self.last_action, err])
        if not self.split:
            return whole
        joints = [np.concatenate([[q[i], dq[i], load[i], self.last_action[i]], err, self.joint_id[i],
                                  self.inbox_values[i].ravel()]) for i in range(N_JOINTS)]
        return np.concatenate([whole] + joints)

    # ---- messages along the chain (split form) ---------------------------------------------------------
    def _reset_messages(self) -> None:
        self.learned = np.zeros((N_JOINTS, MSG_LEARNED))
        self.inbox_values = np.zeros((N_JOINTS, 2, MSG_LEARNED))  # slot 0: from i - 1, slot 1: from i + 1
        self.inbox_sent = np.full((N_JOINTS, 2), -1)
        self.in_flight = []  # (delivery step, sent step, receiver, slot, values), in the order sent

    def _exchange_messages(self) -> None:
        t, c = self.t, self.cfg
        self._deliver(t)
        loss, delay, jitter = float(c["msg_loss"]), int(c["msg_delay"]), int(c["msg_jitter"])
        for dst in range(N_JOINTS):
            for slot, src in ((0, dst - 1), (1, dst + 1)):
                if not 0 <= src < N_JOINTS:
                    continue
                if loss > 0.0 and self.net_rng.random() < loss:
                    continue
                extra = delay + (int(self.net_rng.integers(0, jitter + 1)) if jitter > 0 else 0)
                self.in_flight.append((t + 1 + extra, t, dst, slot, self.learned[src].copy()))

    def _deliver(self, t: int) -> None:
        keep = []
        for item in self.in_flight:
            at, sent, dst, slot, values = item
            if at > t:
                keep.append(item)
            elif sent > self.inbox_sent[dst, slot]:
                self.inbox_values[dst, slot] = values
                self.inbox_sent[dst, slot] = sent
        self.in_flight = keep

    # ---- API -----------------------------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        m, d, c = self.m, self.d, self.cfg
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.home + self.rng.uniform(-c["init_joint_noise"], c["init_joint_noise"], self.nu)
        d.ctrl[:] = d.qpos[self.qadr]
        mujoco.mj_forward(m, d)
        self.t = 0
        self.last_action = np.zeros(self.nu)
        self.last_dq = d.qvel[self.vadr].copy()
        self.ep_return = 0.0
        if self.split:
            self._reset_messages()
        self._sample_target()
        return self._obs()

    def step(self, action: np.ndarray):
        """Returns obs (after auto-reset when done), reward, done, info."""
        m, d, c, w = self.m, self.d, self.cfg, self.w
        a = np.asarray(action, dtype=float)
        if self.split:  # per-joint actions in chain order -> joint actions, and learned values
            per = a.reshape(N_JOINTS, JOINT_ACT)
            a = per[:, 0].copy()
            self.learned = np.clip(per[:, 1:], -c["msg_clip"], c["msg_clip"])
        a = np.clip(a, -c["action_clip"], c["action_clip"])
        d.ctrl[:] = self.home + c["action_scale"] * a
        mujoco.mj_step(m, d, nstep=self.nstep)
        # After mj_step the positions of bodies and sites are those at the start of its last substep; recompute them
        # from the state, so that the end's position is the same as after a restore (set_state) and one substep newer.
        mujoco.mj_kinematics(m, d)
        self.t += 1

        dq = d.qvel[self.vadr]
        err = float(np.linalg.norm(self.target - self.end_position()))
        terms = {
            "tracking_pos": np.exp(-err ** 2 / c["tracking_sigma"]),
            "dof_vel": float(np.sum(dq ** 2)),
            "dof_acc": float(np.sum(((dq - self.last_dq) / self.dt) ** 2)),
            "torques": float(np.sum(d.actuator_force ** 2)),
            "action_rate": float(np.sum((a - self.last_action) ** 2)),
        }
        rew = 0.0
        for k, v in terms.items():
            r = w[k] * v * self.dt
            self.term_sums[k] += r
            rew += r
        rew = max(rew, 0.0)
        self.ep_return += rew
        self.last_action = a
        self.last_dq = dq.copy()
        if self.split:
            self._exchange_messages()
        time_out = self.t >= self.max_steps
        info = {"pos_err": err, "fell": False, "time_out": time_out, "ep_len": self.t, "ep_return": self.ep_return,
                "since_target": (self.t - 1) % self.resample_every + 1}
        if time_out:
            obs = self.reset()
        else:
            if self.t % self.resample_every == 0:
                self._sample_target()
            obs = self._obs()
        return obs, rew, time_out, info

    # ---- exact save / restore (for resumable, deterministic runs) ----------------------------------------
    _SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

    def get_state(self) -> dict:
        st = np.empty(mujoco.mj_stateSize(self.m, self._SPEC))
        mujoco.mj_getState(self.m, self.d, st, self._SPEC)
        s = {"phys": st, "rng": self.rng.bit_generator.state, "t": self.t, "target": self.target.copy(),
             "last_action": self.last_action.copy(), "last_dq": self.last_dq.copy(), "ep_return": self.ep_return}
        if self.split:
            s.update(net_rng=self.net_rng.bit_generator.state, learned=self.learned.copy(),
                     inbox_values=self.inbox_values.copy(), inbox_sent=self.inbox_sent.copy(),
                     in_flight=[(at, sent, dst, slot, v.copy()) for at, sent, dst, slot, v in self.in_flight])
        return s

    def set_state(self, s: dict) -> None:
        mujoco.mj_setState(self.m, self.d, s["phys"], self._SPEC)
        mujoco.mj_forward(self.m, self.d)
        self.rng.bit_generator.state = s["rng"]
        for k in ("t", "target", "last_action", "last_dq", "ep_return"):
            v = s[k]
            setattr(self, k, v.copy() if isinstance(v, np.ndarray) else v)
        if self.split:
            self.net_rng.bit_generator.state = s["net_rng"]
            self.learned, self.inbox_values = s["learned"].copy(), s["inbox_values"].copy()
            self.inbox_sent = s["inbox_sent"].copy()
            self.in_flight = [(at, sent, dst, slot, v.copy()) for at, sent, dst, slot, v in s["in_flight"]]
