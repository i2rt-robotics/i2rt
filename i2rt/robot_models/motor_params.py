"""Joint limits and dynamics from motor_params.yml, the one source for the sim-ready URDF values.

An arm joint takes its motor's values as is. A gripper's leader finger, and an arm joint behind a linkage (the 7-DOF
arms' joint6), take their motor's values reflected through the transmission n = d(motor angle)/d(joint coordinate),
assumed lossless: effort * n, velocity / n, friction * n, damping * n², armature * n².
"""

import math
import os
from dataclasses import dataclass

import yaml

from i2rt.robots.utils import ArmType, _load_arm_config

PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "motor_params.yml")
_GRIPPER_CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robots", "config")


@dataclass(frozen=True)
class JointDynamics:
    """SI values at the joint: N·m and rad for a revolute joint, N and m for a prismatic one."""

    effort: float
    velocity: float
    damping: float
    friction: float
    armature: float


def load_params() -> dict:
    with open(PARAMS_PATH) as f:
        return yaml.safe_load(f)


def _reflect(motor: str, n: float) -> JointDynamics:
    values = JointDynamics(**load_params()["motors"][motor])
    return JointDynamics(
        effort=values.effort * n,
        velocity=values.velocity / n,
        damping=values.damping * n**2,
        friction=values.friction * n,
        armature=values.armature * n**2,
    )


def linkage_ratio(arm: ArmType, joint: str) -> float:
    """n for ``joint`` of ``arm``: 1 for direct drive, the linkage's at the middle of the joint's range otherwise."""
    linkage = _load_arm_config(arm).transmissions.get(int(joint.removeprefix("joint")) - 1)
    if linkage is None:
        return 1.0
    middle = sum(linkage.joint_from_motor(end) for end in linkage.motor_range) / 2
    return 1 / linkage.ratio(linkage.motor_from_joint(middle))


def arm_joint(arm: ArmType, joint: str) -> JointDynamics:
    """The arm joint ``joint`` (``joint1``, ...) of ``arm``."""
    _, driver_type = _load_arm_config(arm).motor_list[int(joint.removeprefix("joint")) - 1]
    return _reflect(load_params()["driver_types"][driver_type], linkage_ratio(arm, joint))


def transmission_ratio(gripper: str) -> float:
    """n in rad/m for ``gripper``, from its transmission in motor_params.yml and its config's limiter block."""
    spec = load_params()["grippers"][gripper]
    with open(os.path.join(_GRIPPER_CONFIG_DIR, f"{gripper}.yml")) as f:
        limiter = yaml.safe_load(f)["limiter"]
    if spec["transmission"] == "linear":
        return limiter["motor_stroke"] / (limiter["gripper_stroke"] / 2)
    assert spec["transmission"] == "crank", f"{gripper}: unknown transmission {spec['transmission']!r}"
    closed, opened = limiter["gripper_close_angle"], limiter["gripper_open_angle"]
    radius = limiter["gripper_stroke"] / (2 * (math.cos(closed) - math.cos(opened)))
    return 1 / (radius * math.sin(spec["crank_angle"]))


def gripper_finger(gripper: str) -> JointDynamics | None:
    """The leader finger of ``gripper``, or None for a gripper motor_params.yml does not cover."""
    params = load_params()
    if gripper not in params["grippers"]:
        return None
    return _reflect(params["grippers"][gripper]["motor"], transmission_ratio(gripper))
