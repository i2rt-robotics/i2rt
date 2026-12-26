"""``max_gripper_force``: the gripper motor is never sent a frame that pushes harder than the cap."""

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.tests.test_arm_7dof import _real_robot
from i2rt.robots.utils import ArmType, GripperType

GRIPPER = 6
CAP_TORQUE = 20.0 * 0.095 / 6.57  # 20 N through the linear drive, lossless


def test_every_gripper_frame_stays_under_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    # The fake chain's jaw sits still at 0 rad, the middle of these limits, as if blocked by an object there.
    robot = _real_robot(
        monkeypatch,
        ArmType.YAM,
        GripperType.LINEAR_4310,
        gripper_limits_override=np.array([-3.0, 3.0]),
        max_gripper_force=20.0,
    )
    frames: List[Tuple[np.ndarray, Dict[str, Any]]] = []
    states = robot.motor_chain.read_states()

    def record(torques: np.ndarray, **command: Any) -> list:
        frames.append((torques.copy(), command))
        return states

    robot.motor_chain.set_commands = record

    def torque_sent_for(opening: float) -> float:
        """What the motor's own PD law makes of the last frame, with the jaw at rest at 0 rad."""
        robot.command_joint_pos(np.append(np.zeros(6), opening))
        time.sleep(0.1)
        torques, command = frames[-1]
        assert command["kd"][GRIPPER] == pytest.approx(CAP_TORQUE * 0.095 / 6.57 / 0.03), "closing speed not limited"
        return (
            torques[GRIPPER]
            + command["kp"][GRIPPER] * command["pos"][GRIPPER]
            + command["kd"][GRIPPER] * command["vel"][GRIPPER]
        )

    try:
        assert torque_sent_for(0.0) == pytest.approx(-CAP_TORQUE)
        assert torque_sent_for(1.0) == pytest.approx(CAP_TORQUE)
        # 0.006 rad from the target the PD asks for less than the cap and is left alone.
        assert torque_sent_for(0.501) == pytest.approx(20.0 * 0.006)
    finally:
        robot.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gripper_type": GripperType.CRANK_4310},
        {"gripper_type": GripperType.NO_GRIPPER},
        {"max_gripper_force": 0.0},
        {"arm_type": ArmType.YAM_7DOF_RIGHT, "control_mode": "osc"},
    ],
    ids=["crank", "no-gripper", "zero-force", "osc"],
)
def test_a_cap_that_cannot_be_honoured_is_refused(kwargs: Dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="max_gripper_force"):
        get_yam_robot(**{"sim": True, "max_gripper_force": 20.0, **kwargs})
