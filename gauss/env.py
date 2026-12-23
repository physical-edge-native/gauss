"""Walking that follows a commanded velocity on flat ground, for the central form (one policy sees every sensor)
and the neighbours-only split form (one controller per leg, exchanging messages with its two neighbours).

Builds on ``gauss.sim`` (position servos with PD gains computed inside MuJoCo, torque limits of the
models kept, physics 2 ms, control 20 ms = 50 Hz).

Observation (57 for a 12-joint robot), all in the base (body) frame:
    base angular velocity * 0.25 (3), gravity direction (3), command * (2, 2, 0.25) (3),
    joint positions - standing pose (12), joint velocities * 0.05 (12),
    joint loads (12): actuator force / the actuator's force limit, in [-1, 1] (#25), previous action (12)
    [+ foot contact (4), 1 = touching the floor, in actuator leg order, when config "obs_foot_contact" is set]
Action (12): joint-target offsets from the standing pose, target = stand + action_scale * action.

Split form (config "form": "split"): the legs are numbered in the ring order of LEGS (FL, FR, RR, RL; the upstream
models call the hind legs "R" for rear), and each leg's neighbours are the other leg at the same end of the body and
the other leg on the same side. The observation is the whole-body observation (as above, always with foot contact;
for the critic, used only in training) followed by the four legs' own observations (LEG_OBS values each):
    own joint positions - standing pose (3), own joint velocities * 0.05 (3), own joint loads (3),
    own previous joint action (3),
    own foot contact (1), base angular velocity * 0.25 (3), gravity direction (3), command scaled as above (3),
    leg identifier (one-hot, 4), message from the neighbour at the same end (1 + MSG_LEARNED),
    message from the neighbour on the same side (1 + MSG_LEARNED)
The action is the four legs' actions in LEGS order, each 3 joint-target offsets (as above) and MSG_LEARNED learned
values that the leg sends, clipped to [-msg_clip, msg_clip]. A message is the sender's foot contact after the step
and its learned values. Messages sent at control step t arrive at step t + 1 + extra delay (the receiver's
observation after step t + 1 shows them), so a leg sees its neighbours one control step later than its own sensors.
Each directed message is lost with probability msg_loss; the extra delay is msg_delay + a uniform integer in
0..msg_jitter control steps. Both are drawn from the env's own network generator, seeded by (seed, env_id, 1).
Rewards follow the usual legged-RL terms (legged_gym); each term is weight * value * dt and the total
per step is clipped at 0 from below ("only positive rewards"), as legged_gym does for flat ground.

Deterministic: each env draws everything from its own numpy Generator seeded by (seed, env_id).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import gait, sim

CONFIG = {
    "episode_s": 20.0,
    "command_resample_s": 5.0,
    "command_ranges": {"vx": (-0.5, 1.0), "vy": (-0.3, 0.3), "yaw": (-0.5, 0.5)},
    "small_command_to_zero": 0.2,  # |(vx, vy)| below this -> (0, 0), as legged_gym
    "action_scale": 0.25,  # rad
    "action_clip": 4.0,  # in action units (= 1 rad)
    "obs_scales": {"ang_vel": 0.25, "dof_vel": 0.05, "command": (2.0, 2.0, 0.25)},
    "init_joint_noise": 0.1,  # rad, uniform
    "init_vel_noise": 0.1,  # m/s and rad/s on the base, uniform
    "tilt_limit_cos": 0.5,  # terminate when the base's up axis is more than 60 deg from vertical
    "tracking_sigma": 0.25,  # (m/s)^2, width of the linear tracking term
    "tracking_sigma_yaw": 0.25,  # (rad/s)^2, width of the yaw tracking term
    "feet_air_time_target": 0.5,  # s, for A2; scaled per robot in ROBOT_CONFIG
    "form": "central",  # or "split"
    "obs_foot_contact": False,  # central form: add foot contact (4) to the observation (equal sensors to split)
    "msg_loss": 0.0,  # split form: probability that a message is lost
    "msg_delay": 0,  # split form: extra delay of every message, in control steps
    "msg_jitter": 0,  # split form: a uniform integer in 0..msg_jitter control steps added to the delay
    "msg_clip": 1.0,  # split form: the learned message values are clipped to [-msg_clip, msg_clip]
    # Left out of this dict, so that existing checkpoints still resume: "msg_same_step" (split form, diagnostic, #25)
    # makes a step's messages arrive in that same step's observation instead of one step later.
}

LEGS = ("FL", "FR", "RR", "RL")  # ring order: front-left, front-right, hind-right, hind-left
# Leg prefixes in the models that name the hind legs differently (erg: H for hind), mapped to LEGS.
LEG_ALIASES = {"HR": "RR", "HL": "RL"}
# Settings that differ per robot, applied over CONFIG unless the caller sets them.
# erg: erg's command ranges (erg/env.py COMMAND_MAX at the pinned commit: 0.23 m/s, 0.12 m/s, 0.8 rad/s), and the
# small-command threshold scaled with the forward range (0.2 of the largest forward speed, as for A2 and Go2), so
# that most of erg's commands are not set to zero (with 0.2 m/s, 81 % of them would be).
# The tracking widths are scaled with the square of the largest command (forward for the linear term, yaw for the
# yaw term), so that standing still at the largest command earns the same share of the tracking reward as on A2 and
# Go2 (exp(-4) linear, exp(-1) yaw). With 0.25 (m/s)^2, standing would earn 81 % of the linear term at erg's size.
def _scaled_widths(ranges: dict) -> dict:
    base = CONFIG["command_ranges"]
    return {"tracking_sigma": CONFIG["tracking_sigma"] * (ranges["vx"][1] / base["vx"][1]) ** 2,
            "tracking_sigma_yaw": CONFIG["tracking_sigma_yaw"] * (ranges["yaw"][1] / base["yaw"][1]) ** 2}


# Hip height h (m): mean height of the thigh joints above the floor in the settled standing pose (WalkEnv.qpos0),
# measured with MuJoCo 4.0.1 at the pinned model commits (a test checks it to 1 mm). The feet-air-time target scales
# with the time unit t0 = sqrt(h / g), with A2 as the reference (legged_gym's 0.5 s), so that every robot is asked
# for the same swing time in units of t0 (docs/research/2026-11-30-dynamic-similarity-across-sizes.md).
HIP_HEIGHT = {"a2": 0.412, "go2": 0.244, "erg": 0.151}


def _scaled_air_time(robot: str) -> dict:
    return {"feet_air_time_target": CONFIG["feet_air_time_target"] * math.sqrt(HIP_HEIGHT[robot] / HIP_HEIGHT["a2"])}


_ERG_RANGES = {"vx": (-0.23, 0.23), "vy": (-0.12, 0.12), "yaw": (-0.8, 0.8)}
ROBOT_CONFIG = {"erg": {"command_ranges": _ERG_RANGES,
                        "small_command_to_zero": 0.2 * 0.23 / CONFIG["command_ranges"]["vx"][1],
                        **_scaled_widths(_ERG_RANGES), **_scaled_air_time("erg")},
                "go2": _scaled_air_time("go2")}
N_LEGS = 4
LEG_JOINTS = 3
MSG_LEARNED = 4  # learned values in each message
MSG_SIZE = 1 + MSG_LEARNED  # foot contact, learned values
# Each leg's two neighbours in LEGS order: slot 0 the other leg at the same end, slot 1 the other leg on the same side.
NEIGHBOURS = np.array([[i ^ 1, 3 - i] for i in range(N_LEGS)])
LEG_OBS = 4 * LEG_JOINTS + 1 + 9 + N_LEGS + 2 * MSG_SIZE  # 36
LEG_ACT = LEG_JOINTS + MSG_LEARNED  # 7

# Weights; the reward per step is sum(weight * term * dt), then clipped at 0.
REWARD_WEIGHTS = {
    "tracking_lin_vel": 1.0,  # exp(-|v_xy,cmd - v_xy|^2 / sigma)
    "tracking_ang_vel": 0.5,  # exp(-(yaw_cmd - w_z)^2 / sigma_yaw)
    "lin_vel_z": -2.0,  # v_z^2
    "ang_vel_xy": -0.05,  # w_x^2 + w_y^2
    "torques": -1e-5,  # sum tau^2
    "dof_acc": -2.5e-7,  # sum ((dq - dq_prev) / dt)^2
    "action_rate": -0.01,  # sum (a - a_prev)^2
    "feet_air_time": 1.0,  # sum over touchdowns of (air_time - 0.5 s), only when commanded to move
    "termination": 0.0,  # 1 on a fall (kept for recording; 0 as in legged_gym flat)
}


class WalkEnv:
    def __init__(self, robot: str = "a2", seed: int = 0, env_id: int = 0, config=None, weights=None, model=None):
        """``model``: a compiled ``sim.build_model(robot)`` to share between envs in one process (the
        compiled A2 model takes about 250 MB of memory, one MjData about 1 MB)."""
        self.cfg = {**CONFIG, **ROBOT_CONFIG.get(robot, {}), **(config or {})}
        self.w = dict(REWARD_WEIGHTS, **(weights or {}))
        m = model if model is not None else sim.build_model(robot)
        self.robot, self.m, self.d = robot, m, mujoco.MjData(m)
        self.nstep = int(round(sim.CONTROL_PERIOD / sim.PHYSICS_TIMESTEP))
        self.dt = sim.CONTROL_PERIOD
        self.nu = m.nu
        jids = m.actuator_trnid[:, 0]
        self.qadr = sim.actuated_qpos_addresses(m)
        self.vadr = m.jnt_dofadr[jids].copy()
        self.stand = sim.stand_targets(m, robot)
        self.force_limit = m.actuator_forcerange[:, 1].copy()  # every model's actuators are force-limited
        assert (self.force_limit > 0).all(), self.force_limit
        # Joint load is computed from the state and the command (not read from d.actuator_force, which after
        # mj_step holds the force at the start of the last substep and so would differ after a resume).
        # Every actuator here is an affine position servo on one joint: f = g * ctrl + b0 + b1 * l + b2 * v.
        assert (m.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED).all()
        assert (m.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE).all()
        self.act_gear = m.actuator_gear[:, 0].copy()
        self.act_gain = m.actuator_gainprm[:, 0].copy()
        self.act_bias = m.actuator_biasprm[:, 0:3].copy()
        self.force_low = m.actuator_forcerange[:, 0].copy()
        # MuJoCo clips the command to the control range first where an actuator has one (erg's servos do).
        limited = m.actuator_ctrllimited.astype(bool)
        self.ctrl_low = np.where(limited, m.actuator_ctrlrange[:, 0], -np.inf)
        self.ctrl_high = np.where(limited, m.actuator_ctrlrange[:, 1], np.inf)
        self.d.qpos[self.qadr] = self.stand
        self.d.qpos[2] = sim.START_HEIGHT[robot]
        self.d.ctrl[:] = self.stand
        self.max_steps = int(round(self.cfg["episode_s"] / self.dt))
        self.resample_every = int(round(self.cfg["command_resample_s"] / self.dt))
        # Body classes for contacts with the floor: feet (sphere geoms on the lower legs) and fall bodies.
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        foot_suffix = "_" + sim.FOOT_BODY[robot]
        calf_bodies = [b for b in range(m.nbody) if m.body(b).name.endswith(foot_suffix)]
        self.foot_geoms = np.array(
            [g for b in calf_bodies for g in range(m.ngeom)
             if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g]])
        assert len(self.foot_geoms) == 4, self.foot_geoms
        fall_body = np.zeros(m.nbody, bool)
        for b in range(1, m.nbody):
            name = m.body(b).name
            fall_body[b] = not name.endswith(foot_suffix)  # base, hips, thighs
        self.fall_geom = fall_body[m.geom_bodyid]
        self.foot_index = -np.ones(m.ngeom, int)
        self.foot_index[self.foot_geoms] = np.arange(4)
        # Nominal initial state: the standing pose after settling for 1 s.
        mujoco.mj_step(m, self.d, nstep=500)
        self.qpos0 = self.d.qpos.copy()
        self.qpos0[0:2] = 0.0
        self.qpos0[3:7] = (1, 0, 0, 0)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, env_id]))
        # Legs: actuator indices of each leg's joints and the index of its foot in _contacts(), in LEGS order.
        leg_of = lambda name: LEG_ALIASES.get(name.split("_")[0], name.split("_")[0])  # noqa: E731
        prefix = [leg_of(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)) for j in jids]
        self.leg_act = np.array([[i for i in range(self.nu) if prefix[i] == leg] for leg in LEGS])
        assert self.leg_act.shape == (N_LEGS, LEG_JOINTS), prefix
        foot_leg = [leg_of(m.body(m.geom_bodyid[g]).name) for g in self.foot_geoms]
        self.leg_foot = np.array([foot_leg.index(leg) for leg in LEGS])
        # Foot contact in actuator leg order (the order of the legs' joints in the whole-body observation).
        self.act_leg_foot = np.array([self.leg_foot[LEGS.index(prefix[i])] for i in range(0, self.nu, LEG_JOINTS)])
        self.form = self.cfg["form"]
        assert self.form in ("central", "split"), self.form
        self.split = self.form == "split"
        self.with_contact = self.split or bool(self.cfg["obs_foot_contact"])
        # Diagnostic only (#25), not in CONFIG so that existing runs and checkpoints are unchanged: a shared gait clock,
        # (sin, cos) of 2 pi t / period with t the time since the episode's start, appended to the base sensors in the
        # whole-body observation and in every leg's observation.
        self.clock_period = self.cfg.get("gait_clock_period")
        # Effect study only (#66), not in CONFIG either: the base gait (gauss.gait), the same for both forms. Its joint
        # offsets are added to the targets, and the policies see its clock (period gauss.gait.period(robot)).
        self.base_gait = bool(self.cfg.get("base_gait"))
        # Faults for evaluation only (#66, H4 and H6), not in CONFIG: from control step `start` of every episode, one
        # leg (index in LEGS) has its controller stopped (its joint targets, and in the split form its learned message
        # values, are held at their last values), or its joint sensors (position, velocity, load) frozen at their
        # values at `start` or given Gaussian noise. Applied identically to both forms; the noise has its own generator.
        self.stop_fault = self.cfg.get("stop_fault")  # {"leg": int, "start": int}
        self.sensor_fault = self.cfg.get("sensor_fault")  # {"leg": int, "start": int, "mode": "freeze" | "noise",
        #   "sigma": (rad, rad/s, share of the force limit)}
        self.fault_rng = np.random.default_rng(np.random.SeedSequence([seed, env_id, 2]))
        if self.base_gait:
            assert robot in gait.ROBOTS, f"no base gait for {robot}"
            assert self.clock_period in (None, gait.period(robot)), "the base gait's clock has the gait's period"
            self.clock_period = gait.period(robot)
        self.n_clock = 2 if self.clock_period else 0
        self.critic_dim = 9 + 4 * self.nu + 4 * self.with_contact + self.n_clock  # the whole-body observation
        if self.split:
            assert self.nu == N_LEGS * LEG_JOINTS
            # The message network has its own generator, so the env's other draws do not depend on it.
            self.net_rng = np.random.default_rng(np.random.SeedSequence([seed, env_id, 1]))
            self.leg_id = np.eye(N_LEGS)
            self.obs_dim = self.critic_dim + N_LEGS * (LEG_OBS + self.n_clock)
            self.act_dim = N_LEGS * LEG_ACT
        else:
            self.obs_dim = self.critic_dim
            self.act_dim = self.nu
        self.term_sums = {k: 0.0 for k in self.w}
        self.reset()

    # ---- helpers -------------------------------------------------------------------------------------
    def _rot(self) -> np.ndarray:
        mat = np.empty(9)
        mujoco.mju_quat2Mat(mat, self.d.qpos[3:7])
        return mat.reshape(3, 3)  # body -> world

    def _sample_command(self) -> None:
        cr = self.cfg["command_ranges"]
        c = np.array([self.rng.uniform(*cr["vx"]), self.rng.uniform(*cr["vy"]), self.rng.uniform(*cr["yaw"])])
        if np.hypot(c[0], c[1]) < self.cfg["small_command_to_zero"]:
            c[0:2] = 0.0
        self.command = c

    def _contacts(self):
        d = self.d
        n = d.ncon
        foot = np.zeros(4, bool)
        fall = False
        if n:
            g = d.contact.geom[:n]
            other = np.where(g[:, 0] == self.floor, g[:, 1], np.where(g[:, 1] == self.floor, g[:, 0], -1))
            other = other[other >= 0]
            fi = self.foot_index[other]
            foot[fi[fi >= 0]] = True
            fall = bool(self.fall_geom[other].any())
        return foot, fall

    def _actuator_force(self) -> np.ndarray:
        d = self.d
        length = self.act_gear * d.qpos[self.qadr]
        velocity = self.act_gear * d.qvel[self.vadr]
        b = self.act_bias
        ctrl = np.clip(d.ctrl, self.ctrl_low, self.ctrl_high)
        f = self.act_gain * ctrl + b[:, 0] + b[:, 1] * length + b[:, 2] * velocity
        return np.clip(f, self.force_low, self.force_limit)

    def _obs(self) -> np.ndarray:
        d, s = self.d, self.cfg["obs_scales"]
        R = self._rot()
        imu_cmd = [
            d.qvel[3:6] * s["ang_vel"],  # free joint angular velocity is in the body frame
            -R[2, :],  # gravity (0, 0, -1) in the body frame
            self.command * np.asarray(s["command"]),
        ]
        if self.n_clock:
            ph = 2.0 * np.pi * self.t * self.dt / float(self.clock_period)
            imu_cmd.append(np.array([np.sin(ph), np.cos(ph)]))
        q = d.qpos[self.qadr] - self.stand
        dq = d.qvel[self.vadr] * s["dof_vel"]
        load = self._actuator_force() / self.force_limit
        f = self.sensor_fault
        if f and self.t >= f["start"]:
            j = self.leg_act[f["leg"]]
            if f["mode"] == "freeze":
                if self.t == f["start"] or self.frozen is None:
                    self.frozen = (q[j].copy(), dq[j].copy(), load[j].copy())
                q[j], dq[j], load[j] = self.frozen
            else:
                sq, sdq, sl = f["sigma"]
                q[j] += self.fault_rng.normal(0.0, sq, len(j))
                dq[j] += self.fault_rng.normal(0.0, sdq * s["dof_vel"], len(j))
                load[j] += self.fault_rng.normal(0.0, sl, len(j))
        whole = imu_cmd + [q, dq, load, self.last_action]
        if self.with_contact:
            whole.append(self.contact[self.act_leg_foot].astype(float))
        if not self.split:
            return np.concatenate(whole)
        contact = self.contact[self.leg_foot].astype(float)
        imu_cmd = np.concatenate(imu_cmd)
        legs = [np.concatenate([q[a], dq[a], load[a], self.last_action[a], contact[i:i + 1], imu_cmd, self.leg_id[i],
                                self.inbox_values[i].ravel()]) for i, a in enumerate(self.leg_act)]
        return np.concatenate(whole + legs)

    # ---- messages between legs (split form) ------------------------------------------------------------
    def _reset_messages(self) -> None:
        self.learned = np.zeros((N_LEGS, MSG_LEARNED))
        # What each leg last received from each of its two neighbours, and the step that message was sent at.
        self.inbox_values = np.zeros((N_LEGS, 2, MSG_SIZE))
        self.inbox_sent = np.full((N_LEGS, 2), -1)
        self.in_flight = []  # (delivery step, sent step, receiver, slot, values), in the order sent

    def _exchange_messages(self) -> None:
        """At control step t: deliver the messages due by t (sent at t - 1 or earlier), then send this step's
        messages. A receiver keeps the newest message (by sent step) from each neighbour. When a message is lost,
        or has not arrived yet, the receiver keeps the last value it received (zeros before the first), so to the
        controller a lost message looks the same as a late one."""
        t, c = self.t, self.cfg
        self._deliver(t)
        contact = self.contact[self.leg_foot]
        loss, delay, jitter = float(c["msg_loss"]), int(c["msg_delay"]), int(c["msg_jitter"])
        same = bool(c.get("msg_same_step", False))
        for dst in range(N_LEGS):
            for slot in range(2):
                src = NEIGHBOURS[dst, slot]
                # Draws only when the network is faulty, so that the ideal network uses no random numbers.
                if loss > 0.0 and self.net_rng.random() < loss:
                    continue
                extra = delay + (int(self.net_rng.integers(0, jitter + 1)) if jitter > 0 else 0)
                values = np.concatenate([[float(contact[src])], self.learned[src]])
                self.in_flight.append((t + (0 if same else 1) + extra, t, dst, slot, values))
        if same:  # diagnostic only (#25): this step's messages are in the observation after this step
            self._deliver(t)

    def _deliver(self, t: int) -> None:
        """Deliver the messages due by control step t; a receiver keeps the newest (by sent step) per neighbour."""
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
        m, d, rng, c = self.m, self.d, self.rng, self.cfg
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.qpos0
        d.qpos[self.qadr] = self.stand + rng.uniform(-c["init_joint_noise"], c["init_joint_noise"], self.nu)
        d.qvel[0:6] = rng.uniform(-c["init_vel_noise"], c["init_vel_noise"], 6)
        d.ctrl[:] = self.stand
        mujoco.mj_forward(m, d)
        self.t = 0
        self.frozen = None
        self.held = None
        self.last_action = np.zeros(self.nu)
        self.last_dq = d.qvel[self.vadr].copy()
        self.air_time = np.zeros(4)
        self.last_foot = np.zeros(4, bool)
        self.contact = self._contacts()[0]  # for the observation (last_foot is the reward's, zeros after a reset)
        self.ep_return = 0.0
        if self.split:
            self._reset_messages()
        self._sample_command()
        return self._obs()

    def step(self, action: np.ndarray):
        """Returns obs (after auto-reset when done), reward, done, info."""
        m, d, c, w = self.m, self.d, self.cfg, self.w
        a = np.asarray(action, dtype=float)
        if self.split:  # per-leg actions in LEGS order -> joint actions in actuator order, and learned values
            legs = a.reshape(N_LEGS, LEG_ACT)
            a = np.empty(self.nu)
            a[self.leg_act] = legs[:, :LEG_JOINTS]
            self.learned = np.clip(legs[:, LEG_JOINTS:], -c["msg_clip"], c["msg_clip"])
        a = np.clip(a, -c["action_clip"], c["action_clip"])
        g = self.stop_fault
        if g and self.t >= g["start"]:
            j = self.leg_act[g["leg"]]
            if self.held is None:
                self.held = (a[j].copy(), self.learned[g["leg"]].copy() if self.split else None)
            a[j] = self.held[0]
            if self.split:
                self.learned[g["leg"]] = self.held[1]
        d.ctrl[:] = self.stand + c["action_scale"] * a
        if self.base_gait:
            d.ctrl[self.leg_act] += gait.offsets(self.t * self.dt, LEGS, self.robot)
        mujoco.mj_step(m, d, nstep=self.nstep)
        self.t += 1

        R = self._rot()
        v_body = R.T @ d.qvel[0:3]
        w_body = d.qvel[3:6]
        dq = d.qvel[self.vadr]
        foot, fall_contact = self._contacts()
        fell = fall_contact or (R[2, 2] < c["tilt_limit_cos"])
        time_out = (self.t >= self.max_steps) and not fell

        # feet air time (legged_gym): reward at touchdown
        first_contact = foot & ~self.last_foot & (self.air_time > 0)
        self.air_time += self.dt
        moving = np.hypot(self.command[0], self.command[1]) > 0.1
        air = float(np.sum((self.air_time - c["feet_air_time_target"]) * first_contact)) * moving
        self.air_time[foot] = 0.0
        self.last_foot = foot
        self.contact = foot

        lin_err2 = float(np.sum((self.command[0:2] - v_body[0:2]) ** 2))
        yaw_err2 = float((self.command[2] - w_body[2]) ** 2)
        terms = {
            "tracking_lin_vel": np.exp(-lin_err2 / c["tracking_sigma"]),
            "tracking_ang_vel": np.exp(-yaw_err2 / c["tracking_sigma_yaw"]),
            "lin_vel_z": v_body[2] ** 2,
            "ang_vel_xy": w_body[0] ** 2 + w_body[1] ** 2,
            "torques": float(np.sum(d.actuator_force ** 2)),
            "dof_acc": float(np.sum(((dq - self.last_dq) / self.dt) ** 2)),
            "action_rate": float(np.sum((a - self.last_action) ** 2)),
            "feet_air_time": air,
            "termination": float(fell),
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
        info = {"lin_err": np.sqrt(lin_err2), "yaw_err": np.sqrt(yaw_err2), "fell": fell, "time_out": time_out,
                "ep_len": self.t, "ep_return": self.ep_return, "vx": v_body[0], "cmd_vx": self.command[0]}
        done = fell or time_out
        if done:
            obs = self.reset()
        else:
            if self.t % self.resample_every == 0:
                self._sample_command()
            obs = self._obs()
        return obs, rew, done, info

    # ---- exact save / restore (for resumable, deterministic runs) ----------------------------------------
    _SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

    def get_state(self) -> dict:
        st = np.empty(mujoco.mj_stateSize(self.m, self._SPEC))
        mujoco.mj_getState(self.m, self.d, st, self._SPEC)
        s = {"phys": st, "rng": self.rng.bit_generator.state, "t": self.t, "command": self.command.copy(),
             "last_action": self.last_action.copy(), "last_dq": self.last_dq.copy(),
             "air_time": self.air_time.copy(), "last_foot": self.last_foot.copy(), "contact": self.contact.copy(),
             "ep_return": self.ep_return}
        if self.split:
            s.update(net_rng=self.net_rng.bit_generator.state, learned=self.learned.copy(),
                     inbox_values=self.inbox_values.copy(), inbox_sent=self.inbox_sent.copy(),
                     in_flight=[(at, sent, dst, slot, v.copy()) for at, sent, dst, slot, v in self.in_flight])
        return s

    def set_state(self, s: dict) -> None:
        mujoco.mj_setState(self.m, self.d, s["phys"], self._SPEC)
        mujoco.mj_forward(self.m, self.d)
        self.rng.bit_generator.state = s["rng"]
        for k in ("t", "command", "last_action", "last_dq", "air_time", "last_foot", "ep_return"):
            setattr(self, k, s[k])
        # Checkpoints from before the split form have no "contact"; they never used it in the observation.
        self.contact = s["contact"] if "contact" in s else self.last_foot.copy()
        if self.split:
            self.net_rng.bit_generator.state = s["net_rng"]
            self.learned, self.inbox_values = s["learned"].copy(), s["inbox_values"].copy()
            self.inbox_sent = s["inbox_sent"].copy()
            self.in_flight = [(at, sent, dst, slot, v.copy()) for at, sent, dst, slot, v in s["in_flight"]]
