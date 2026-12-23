"""The base gait of the control effect study (#66; docs/design/2026-12-11-effect-study-control.md).

For that study only, both forms get the same fixed periodic joint pattern, and each policy's action corrects it:
target = standing pose + base gait offset + action_scale * action. It is a classical part of both set-ups and is
counted as such. gauss's own task has no base gait (#25).

The pattern is erg's base gait for its learned controllers: erg.gait at erg 7c2f070 (MIT OR Apache-2.0), a trot
stepping in place (stride 0).

- Diagonal legs move together, half a period apart.
- Each foot is on the ground for the first half of its cycle. In the second half it rises along a half-sine arc of
  height STEP_HEIGHT and comes down at the same place.
- The joint angles come from the two-link inverse kinematics of thigh and shank, with erg's lengths. Abduction stays
  at zero.
- The offsets are taken from the standing pose, which is the same inverse kinematics at the foot's resting point.
  This gives gauss's erg standing pose (gauss.sim.STAND_POSE) exactly.
- Python's math functions are used here, not erg.exactmath. The targets match erg's to rounding, not bit for bit.

Go2 (#95) gets the same pattern, scaled to its size. The two-link model uses Go2's thigh and calf lengths and
starts from gauss's Go2 standing pose (gauss.sim.STAND_POSE). The step height scales with the hip height, and the
period scales with the square root of the hip height, so the gait is dynamically similar (equal Froude number).
Written with an AI assistant.
"""
import math

import numpy as np

# erg.design and erg.gait at erg 7c2f070 (body layout L1); unchanged at a8655b5 (#74).
THIGH = 0.095  # m, hip flexion shaft to knee
SHANK = 0.100  # m, knee to the centre of the foot
STAND_DEPTH = 0.140  # m, standing: foot centre below the hip flexion shaft
FOOT_X = -0.008  # m, standing: foot centre behind the hip flexion shaft
PERIOD = 0.45  # s, one full gait cycle
STEP_HEIGHT = 0.012  # m, foot lift in the air
# Phase of each leg, by gauss's leg names (erg's HL and HR are gauss's RL and RR): diagonal pairs move together.
PHASE = {"FL": 0.0, "FR": 0.5, "RL": 0.5, "RR": 0.0}


# Go2 (#95), MuJoCo Menagerie at the commit pinned in gauss/models.py: the calf body is 0.213 m below the thigh
# joint, and the foot sphere's centre is 0.213 m below the calf joint (and 0.002 m behind it; that offset is left
# out of the two-link model). Hip height: 0.244 m against erg's 0.151 m (docs/design/2026-12-13-go2-stage2.md).
GO2_THIGH = 0.213
GO2_SHANK = 0.213
GO2_SCALE = 0.244 / 0.151


def leg_angles(x: float, z: float, thigh: float = THIGH, shank: float = SHANK) -> tuple[float, float]:
    """Hip flexion and knee angles (rad) that put the foot centre at (x forward, z up) from the hip flexion shaft;
    the knee bent backwards (negative), as in the standing pose."""
    c = (x * x + z * z - thigh * thigh - shank * shank) / (2 * thigh * shank)
    knee = -math.acos(max(-1.0, min(1.0, c)))
    flex = math.atan2(-x, -z) - math.atan2(shank * math.sin(knee), thigh + shank * math.cos(knee))
    return flex, knee


def foot_position(flex: float, knee: float, thigh: float, shank: float) -> tuple[float, float]:
    """The foot centre (x forward, z up) from the hip flexion shaft at these angles: the inverse of leg_angles."""
    return (-(thigh * math.sin(flex) + shank * math.sin(flex + knee)),
            -(thigh * math.cos(flex) + shank * math.cos(flex + knee)))


STAND_FLEX, STAND_KNEE = leg_angles(FOOT_X, -STAND_DEPTH)

# Per robot: thigh, shank, foot x and depth when standing, period, step height.
_GO2_X, _GO2_Z = foot_position(0.9, -1.8, GO2_THIGH, GO2_SHANK)  # gauss.sim.STAND_POSE["go2"]
GAITS = {
    "erg": {"thigh": THIGH, "shank": SHANK, "foot_x": FOOT_X, "stand_depth": STAND_DEPTH, "period": PERIOD,
            "step_height": STEP_HEIGHT},
    "go2": {"thigh": GO2_THIGH, "shank": GO2_SHANK, "foot_x": _GO2_X, "stand_depth": -_GO2_Z,
            "period": PERIOD * math.sqrt(GO2_SCALE), "step_height": STEP_HEIGHT * GO2_SCALE},
}
ROBOTS = set(GAITS)


def period(robot: str = "erg") -> float:
    """One full gait cycle of this robot's base gait (s)."""
    return GAITS[robot]["period"]


def stand_angles(robot: str = "erg") -> tuple[float, float]:
    """Hip flexion and knee of the standing pose, from the two-link model."""
    g = GAITS[robot]
    return leg_angles(g["foot_x"], -g["stand_depth"], g["thigh"], g["shank"])


def leg_offsets(s: float, robot: str = "erg") -> tuple[float, float, float]:
    """One leg's offsets from the standing pose (abduction, hip flexion, knee; rad) at phase s of its cycle."""
    s %= 1.0
    if s < 0.5:  # on the ground, at the resting point
        return 0.0, 0.0, 0.0
    g = GAITS[robot]
    stand_flex, stand_knee = (STAND_FLEX, STAND_KNEE) if robot == "erg" else stand_angles(robot)
    flex, knee = leg_angles(g["foot_x"], -g["stand_depth"] + g["step_height"] * math.sin(math.pi * (s - 0.5) / 0.5),
                            g["thigh"], g["shank"])
    return 0.0, flex - stand_flex, knee - stand_knee


def offsets(t: float, legs, robot: str = "erg") -> np.ndarray:
    """The offsets of the given legs at time t (s), shape (len(legs), 3)."""
    return np.array([leg_offsets(t / period(robot) + PHASE[leg], robot) for leg in legs])


# The work of the base gait per leg and control step, for the count of computation (a classical part, not a network).
# It is counted as the largest case, a foot in the air:
# - transcendental functions: the arc's sine, then arccos, two arctangents, a sine and a cosine in the inverse
#   kinematics (6);
# - multiplications: phase (1), the arc's argument (1), the arc's height (1), x*x and z*z (2), the scaling of the
#   cosine law (1), and SHANK times the knee's sine and cosine (2) (8).
# Additions and comparisons are not counted, as for the networks.
OPERATIONS_PER_LEG = {"transcendental": 6, "multiplications": 8}
