"""``max_gripper_force``: the gripper motor is never sent a frame that pushes harder than the cap."""

import time
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from i2rt.robots import get_robot, utils
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.tests.test_arm_7dof import _FakeChain, _real_robot
from i2rt.robots.utils import ArmType, GripperType

GRIPPER = 6
CAP_TORQUE = 20.0 * 0.095 / 6.57  # 20 N through the linear drive, lossless


class _MovingJaw(_FakeChain):
    """A chain whose gripper motor moves between two stops, on its own clock: time passes only in ``sleep``."""

    INERTIA = 0.00168  # kg m^2 at the motor, the linear_4310 model's armature
    FRICTION = 0.1  # Nm

    def __init__(self, motor_list: List[Any], *args: Any, stops: Tuple[float, float], **kwargs: Any) -> None:
        super().__init__(motor_list, *args, joint6_motor=0.0, **kwargs)
        self.motor_list = motor_list
        self.stops = stops
        self.now = self.vel = self.top_speed = self.torque = self.kd = 0.0

    def set_commands(self, torques: np.ndarray, kd: np.ndarray, **_: Any) -> List[SimpleNamespace]:
        self.torque, self.kd = torques[GRIPPER], kd[GRIPPER]
        return self._states

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        dt = 0.001
        self.now += seconds
        for _ in range(round(seconds / dt)):
            drive = self.torque - self.kd * self.vel
            self.vel += np.sign(drive) * max(abs(drive) - self.FRICTION, 0.0) / self.INERTIA * dt
            self.top_speed = max(self.top_speed, abs(self.vel))
            target = self._states[GRIPPER].pos + self.vel * dt
            self._states[GRIPPER].pos = float(np.clip(target, *self.stops))
            if self._states[GRIPPER].pos != target:
                self.vel = 0.0


def _use_moving_jaw(monkeypatch: pytest.MonkeyPatch, stops: Tuple[float, float]) -> List[_MovingJaw]:
    """Make start-ups sweep a jaw that begins at 0 rad between ``stops``; returns the chains they build."""
    chains: List[_MovingJaw] = []

    def build(*args: Any, **kwargs: Any) -> _MovingJaw:
        chains.append(_MovingJaw(*args, stops=stops, **kwargs))
        monkeypatch.setattr(utils, "time", chains[-1])
        return chains[-1]

    monkeypatch.setattr(get_robot, "DMChainCanInterface", build)
    return chains


def test_start_up_sweep_is_slow_and_still_reaches_both_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    chains = _use_moving_jaw(monkeypatch, stops=(-2.6, 2.7))
    robot = get_yam_robot(gripper_type=GripperType.LINEAR_4310, max_gripper_force=20.0)
    try:
        np.testing.assert_allclose(robot.get_robot_info()["gripper_limits"], [2.7, -2.6], atol=0.01)
        assert chains[0].top_speed * 0.095 / 6.57 <= 0.03, "the jaws hit their stops faster than 30 mm/s"
    finally:
        robot.close()


@pytest.mark.parametrize(
    "stops,max_gripper_force",
    [((-2.6, 1.6), 20.0), ((-2.6, 2.7), 5.0)],
    ids=["jaws-blocked-part-way", "cap-below-friction"],
)
def test_a_short_start_up_sweep_is_refused(
    monkeypatch: pytest.MonkeyPatch, stops: Tuple[float, float], max_gripper_force: float
) -> None:
    chains = _use_moving_jaw(monkeypatch, stops)
    with pytest.raises(RuntimeError, match="max_gripper_force"):
        get_yam_robot(gripper_type=GripperType.LINEAR_4310, max_gripper_force=max_gripper_force).close()
    assert not chains[0].running


def test_editing_the_returned_position_leaves_the_feedback_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = _real_robot(
        monkeypatch, ArmType.YAM, GripperType.LINEAR_4310, gripper_limits_override=np.array([-3.0, 3.0])
    )
    robot.close()  # so no new feedback replaces an edited array before it is read back
    robot.get_joint_pos()[GRIPPER] = 0.0
    assert robot.get_joint_pos()[GRIPPER] == 0.5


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
