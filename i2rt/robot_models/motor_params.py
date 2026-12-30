"""Joint limits and dynamics from motor_params.yml, the one source for the sim-ready URDF values.

An arm joint takes its motor's values as is. A gripper's leader finger takes its motor's values reflected through the
transmission n = d(motor angle)/d(finger displacement), assumed lossless: effort * n, velocity / n, friction * n,
damping * n², armature * n².
"""

import math
import os
from dataclasses import dataclass

import yaml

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


def arm_joint(joint: str) -> JointDynamics:
    """The yam v1 arm joint ``joint`` (``joint1``..``joint6``)."""
    params = load_params()
    return JointDynamics(**params["motors"][params["arm"][joint]])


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
    motor = JointDynamics(**params["motors"][params["grippers"][gripper]["motor"]])
    n = transmission_ratio(gripper)
    return JointDynamics(
        effort=motor.effort * n,
        velocity=motor.velocity / n,
        damping=motor.damping * n**2,
        friction=motor.friction * n,
        armature=motor.armature * n**2,
    )
