import threading
from types import SimpleNamespace
from typing import Any, Callable, List, Tuple, cast

import numpy as np
import pytest

from i2rt.robots.motor_chain_robot import JointCommands, MotorChainRobot, MotorCommandSample
from i2rt.robots.utils import ArmType, GripperType, JointMapper


def _make_robot(n_joints: int, *, kp: float, kd: float) -> Tuple[Any, np.ndarray]:
    """A MotorChainRobot wired just enough to run update() once, without a CAN bus.

    ``__new__`` skips __init__ (which would start control threads and read motors); we set only the
    attributes update() touches and stub the gravity model and _update_joint_state.
    """
    robot = cast(Any, MotorChainRobot.__new__(MotorChainRobot))
    robot._command_lock = threading.Lock()
    robot._state_lock = threading.Lock()
    robot._commands = JointCommands.init_all_zero(n_joints)
    robot._commands.kp = np.full(n_joints, kp)
    robot._commands.kd = np.full(n_joints, kd)
    robot._coulomb_friction = np.zeros(n_joints)
    robot.use_coulomb_friction = False
    robot.gravity_comp_factor = np.ones(n_joints)
    robot._transmissions = {}
    robot._clip_motor_torque = np.inf
    robot._gripper_index = None
    robot._last_motor_torques = None

    gravity = np.arange(1.0, n_joints + 1.0)
    robot._compute_gravity_compensation = lambda _state: gravity
    robot._joint_state = SimpleNamespace(pos=np.zeros(n_joints), vel=np.zeros(n_joints), timestamp=0.0)

    def fake_update_joint_state(motor_torques: np.ndarray, joint_commands: JointCommands) -> None:
        # set_commands() would refresh self._joint_state (and its timestamp) here.
        robot._joint_state = SimpleNamespace(
            pos=np.zeros(n_joints), vel=np.zeros(n_joints), timestamp=robot._joint_state.timestamp + 1.0
        )

    robot._update_joint_state = fake_update_joint_state
    return robot, gravity


def test_callback_fires_once_per_update_with_the_sent_command() -> None:
    n = 7
    robot, gravity = _make_robot(n, kp=80.0, kd=5.0)
    samples: List[MotorCommandSample] = []
    robot._motor_command_callback = samples.append

    MotorChainRobot.update(robot)

    assert len(samples) == 1
    sample = samples[0]
    assert sample.timestamp == 1.0  # the post-_update_joint_state stamp, shared with robot-state
    assert np.array_equal(sample.kp, np.full(n, 80.0))
    assert np.array_equal(sample.kd, np.full(n, 5.0))
    assert np.array_equal(sample.gravity_torque, gravity)  # g * gravity_comp_factor (ones)
    assert np.array_equal(sample.friction_torque, np.zeros(n))  # Coulomb friction disabled
    # No clip and no commanded torque, so the sent torque is exactly the two components.
    assert np.allclose(sample.torque, sample.gravity_torque + sample.friction_torque)


def test_callback_tracks_the_kp_kd_switch() -> None:
    # Drive the real control calls: enter_gravity_comp_idle() holds kp=0 / kd=grav_comp_kd, and
    # command_joint_pos() switches to the configured PD gains. The sample must carry whichever gains
    # are active that cycle.
    n = 7
    robot, _ = _make_robot(n, kp=0.0, kd=0.3)
    # Extra attributes the two real control methods touch (beyond what update() needs).
    robot.motor_chain = [None] * n
    robot._kp = np.full(n, 80.0)
    robot._kd = np.full(n, 5.0)
    robot._grav_comp_kd = np.full(n, 0.3)
    robot._gravity_comp_available = True
    robot._coulomb_friction_configured = False
    robot._clip_robot_joint_pos_command = lambda joint_pos: joint_pos
    robot._joint_to_motor_pos = lambda pos: pos
    robot.remapper = SimpleNamespace(to_robot_joint_pos_space=lambda pos: pos)
    samples: List[MotorCommandSample] = []
    robot._motor_command_callback = samples.append

    robot.enter_gravity_comp_idle()  # idle: kp=0, kd=grav_comp_kd
    MotorChainRobot.update(robot)
    robot.command_joint_pos(np.zeros(n))  # engaged: kp=_kp, kd=_kd
    MotorChainRobot.update(robot)

    assert len(samples) == 2
    assert np.array_equal(samples[0].kp, np.zeros(n))  # idle
    assert np.array_equal(samples[0].kd, np.full(n, 0.3))  # grav_comp_kd
    assert np.array_equal(samples[1].kp, np.full(n, 80.0))  # configured gains
    assert np.array_equal(samples[1].kd, np.full(n, 5.0))


def test_torque_is_post_clip_while_gravity_is_pre_clip() -> None:
    # The sent torque is clamped by the motor-side clip; gravity_torque/friction_torque are the
    # pre-clip joint-space components, so the two deliberately diverge once the clip fires. A
    # consumer must not assume torque == gravity + friction in general.
    n = 7
    robot, gravity = _make_robot(n, kp=0.0, kd=0.3)
    robot._clip_motor_torque = 2.0  # gravity is [1..7], so joints 3..7 saturate
    samples: List[MotorCommandSample] = []
    robot._motor_command_callback = samples.append

    MotorChainRobot.update(robot)

    sample = samples[0]
    assert np.array_equal(sample.gravity_torque, gravity)  # recorded unclipped
    assert np.allclose(sample.torque, np.clip(gravity, -2.0, 2.0))  # sent clipped
    assert not np.allclose(sample.torque, sample.gravity_torque)  # they diverge under clip


def test_update_is_a_noop_without_a_callback() -> None:
    robot, _ = _make_robot(7, kp=80.0, kd=5.0)
    robot._motor_command_callback = None
    MotorChainRobot.update(robot)  # must not raise


N = 7
GOOD = np.full(N, 0.1)
NAN = np.where(np.arange(N) == 2, np.nan, 0.1)


def _commandable_robot(joint_limits: Any = None, gripper_index: Any = None) -> Tuple[Any, List[MotorCommandSample]]:
    """The real command path on a bare robot: no linkage, and by default no joint limits and no gripper."""
    robot, _ = _make_robot(N, kp=80.0, kd=5.0)
    robot._arm_type, robot._gripper_type = ArmType.YAM, GripperType.NO_GRIPPER  # for repr() in the error
    robot.motor_chain = [None] * N
    robot._kp = np.full(N, 80.0)
    robot._kd = np.full(N, 5.0)
    robot._joint_limits = joint_limits
    robot._gripper_index = gripper_index
    robot.remapper = JointMapper({}, N)
    samples: List[MotorCommandSample] = []
    robot._motor_command_callback = samples.append
    return robot, samples


@pytest.mark.parametrize(
    "bad_command",
    [
        lambda robot: robot.command_joint_pos(NAN),
        lambda robot: robot.command_joint_pos(np.full(N, np.inf)),
        lambda robot: robot.command_joint_pos(np.zeros(N - 1)),
        lambda robot: robot.command_joint_pos(np.zeros(N + 1)),
        lambda robot: robot.command_joint_pos([None] * N),
        lambda robot: robot.command_joint_pos(["x"] * N),
        lambda robot: robot.command_joint_state({"pos": GOOD, "vel": NAN}),
        lambda robot: robot.command_joint_state({"pos": GOOD, "vel": np.zeros(N - 1)}),
        lambda robot: robot.command_joint_state({"pos": GOOD, "vel": GOOD, "kp": NAN}),
        lambda robot: robot.command_joint_state({"pos": GOOD, "vel": GOOD, "kd": NAN}),
        lambda robot: robot.update_kp_kd(NAN, GOOD),
        lambda robot: robot.update_kp_kd(GOOD, NAN),
        lambda robot: robot.update_kp_kd(np.zeros(N - 1), GOOD),
        lambda robot: robot.update_kp_kd(GOOD, np.zeros(N - 1)),
    ],
    ids=[
        "pos-nan",
        "pos-inf",
        "pos-short",
        "pos-long",
        "pos-none",
        "pos-text",
        "vel-nan",
        "vel-short",
        "kp-nan",
        "kd-nan",
        "update_kp_kd-kp-nan",
        "update_kp_kd-kd-nan",
        "update_kp_kd-kp-short",
        "update_kp_kd-kd-short",
    ],
)
def test_a_bad_command_is_refused_and_the_last_good_one_is_still_sent(bad_command: Callable[[Any], None]) -> None:
    """A NaN reaching the CAN frames kills the chain's thread, a short array the control loop: refuse both up front.

    The caller gets the ValueError, and the motors keep getting the previous command.
    """
    robot, samples = _commandable_robot()
    robot.command_joint_pos(GOOD)

    with pytest.raises(ValueError, match="finite values"):
        bad_command(robot)
    MotorChainRobot.update(robot)

    assert np.array_equal(samples[-1].pos, GOOD)
    assert np.array_equal(samples[-1].kp, np.full(N, 80.0))
    # A refused update_kp_kd keeps neither gain, so the next command_joint_pos still sends the old ones.
    assert np.array_equal(robot._kp, np.full(N, 80.0)) and np.array_equal(robot._kd, np.full(N, 5.0))
    assert np.array_equal(samples[-1].kd, np.full(N, 5.0))


def test_a_refused_command_leaves_the_callers_array_untouched_with_a_gripper_and_limits() -> None:
    """With a gripper and joint limits the arm part is clipped in place, so the refusal must come first."""
    robot, _ = _commandable_robot(joint_limits=np.tile([-1.0, 1.0], (N - 1, 1)), gripper_index=N - 1)
    bad = np.full(N, 5.0)
    bad[N - 1] = np.nan
    with pytest.raises(ValueError, match="finite values"):
        robot.command_joint_pos(bad)
    assert np.array_equal(bad[: N - 1], np.full(N - 1, 5.0)), "the refused command was clipped in place"

    good = np.full(N, 5.0)
    robot.command_joint_pos(good)
    assert np.array_equal(good, np.full(N, 5.0)), "an accepted command is clipped in a copy, not the caller's array"
    assert np.array_equal(robot._commands.pos, np.append(np.ones(N - 1), 5.0))


def test_a_reused_buffer_cannot_reach_the_frames_after_it_was_checked() -> None:
    """What is stored is a copy, so writing NaN into an accepted buffer and resubmitting it changes nothing."""
    robot, samples = _commandable_robot()
    kp_buf = np.full(N, 40.0)
    robot.command_joint_state({"pos": GOOD, "vel": GOOD, "kp": kp_buf})
    kp_buf[2] = np.nan
    with pytest.raises(ValueError, match="finite values"):
        robot.command_joint_state({"pos": GOOD, "vel": GOOD, "kp": kp_buf})
    MotorChainRobot.update(robot)
    assert np.array_equal(samples[-1].kp, np.full(N, 40.0))

    gains = np.full(N, 60.0)
    robot.update_kp_kd(gains, gains)
    gains *= 2  # after the call: must not change the live gains
    robot.command_joint_pos(GOOD)
    MotorChainRobot.update(robot)
    assert np.array_equal(samples[-1].kp, np.full(N, 60.0)) and np.array_equal(samples[-1].kd, np.full(N, 60.0))
