"""The two idle regimes a viewer can put a robot in: gravity-comp, and literally zero torque.

``MotorChainRobot.update`` sends ``commands.torques + g * gravity_comp_factor + friction``, so
zeroing the command alone is not zero torque -- gravity and friction compensation keep flowing. All
three have to move together, which is what these tests pin. The distinction matters at the motor: one regime holds the
arm up, the other lets it fall.
"""

import threading
import time
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from i2rt.robots import get_robot
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.motor_chain_robot import MotorChainRobot
from i2rt.robots.tests.test_arm_7dof import _FakeChain
from i2rt.robots.utils import ArmType, GripperType

N_MOTORS = 7


def _bare_robot(gravity_comp_available: bool = True) -> Any:
    """A MotorChainRobot with only the attributes the idle helpers touch.

    Built with ``__new__`` rather than a real chain, following the idiom in
    ``test_motor_chain_recording.py``: the constructor opens a CAN socket.
    """
    robot = cast(Any, MotorChainRobot.__new__(MotorChainRobot))
    robot.motor_chain = [None] * N_MOTORS  # len() is all these helpers need
    robot._arm_type = ArmType.YAM
    robot._gripper_type = GripperType.LINEAR_4310
    robot._grav_comp_kd = np.full(N_MOTORS, 0.1)
    robot._kp = np.full(N_MOTORS, 80.0)
    robot._kd = np.full(N_MOTORS, 5.0)
    robot.use_gravity_comp = gravity_comp_available
    robot._gravity_comp_available = gravity_comp_available
    robot.use_coulomb_friction = True
    robot._coulomb_friction_configured = True
    robot._coulomb_friction = np.full(N_MOTORS, 0.2)
    robot.gravity_comp_factor = np.ones(N_MOTORS)
    robot._clip_motor_torque = np.inf
    robot._gripper_index = None
    # Moving, so the friction term -- coulomb_friction * sign(q_dot) -- would fire if left on.
    robot._joint_state = SimpleNamespace(pos=np.zeros(N_MOTORS), vel=np.full(N_MOTORS, 0.5), timestamp=0.0)
    robot._motor_command_callback = None
    robot._command_lock = threading.Lock()
    robot._state_lock = threading.Lock()
    return robot


def _sent_torques(robot: Any) -> np.ndarray:
    """What one ``update()`` hands to the motors, captured instead of sent."""
    sent = []
    robot._update_joint_state = lambda torques, _commands: sent.append(torques)
    robot.update()
    return sent[0]


def test_zero_torque_idle_commands_nothing() -> None:
    """Zero torque, zero PD gains, gravity and friction comp off -- the frame dm_driver.py's loop sends."""
    robot = _bare_robot()
    robot.enter_zero_torque_idle()

    assert robot.use_gravity_comp is False, "gravity comp still on: the motors would hold the arm"
    assert robot.use_coulomb_friction is False, "friction comp still on: it would push the sag along"
    for field in ("torques", "pos", "vel", "kp", "kd"):
        assert np.array_equal(getattr(robot._commands, field), np.zeros(N_MOTORS)), field
    # Everything update() sums on top of the command, with the arm moving.
    assert np.array_equal(_sent_torques(robot), np.zeros(N_MOTORS))


def test_gravity_comp_idle_is_the_way_back() -> None:
    """Re-entering gravity-comp idle restores both halves, so the arm is held again."""
    robot = _bare_robot()
    robot.enter_zero_torque_idle()
    robot.enter_gravity_comp_idle()

    assert robot.use_gravity_comp is True
    assert robot.use_coulomb_friction is True, "the configured friction comp should come back too"
    assert np.array_equal(robot._commands.torques, np.zeros(N_MOTORS))
    assert np.array_equal(robot._commands.kd, robot._grav_comp_kd), "grav-comp idle keeps its damping"


def test_gravity_comp_idle_cannot_resurrect_it_without_a_model() -> None:
    """A robot built without an XML path has no KDL, so it must stay off."""
    robot = _bare_robot(gravity_comp_available=False)
    robot.enter_zero_torque_idle()
    robot.enter_gravity_comp_idle()
    assert robot.use_gravity_comp is False


@pytest.mark.parametrize("arm", [ArmType.YAM, ArmType.YAM_7DOF_RIGHT], ids=lambda a: a.value)
def test_sim_zero_torque_lets_the_arm_fall(arm: ArmType) -> None:
    """In sim the regime is visible as motion: held under gravity comp, falling without it.

    ``disable_gravity_comp`` freezes physics instead (CONTROL mode teleports), so it cannot stand in
    for this -- a frozen arm would show the operator a still picture of a limb that is really
    dropping.
    """
    window = 0.4

    def drift(robot: Any) -> float:
        """Largest joint movement over one window, in rad."""
        before = robot.get_joint_pos().copy()
        time.sleep(window)
        return float(np.max(np.abs(robot.get_joint_pos() - before)))

    robot = get_yam_robot(arm_type=arm, gripper_type=GripperType.LINEAR_4310, sim=True)
    try:
        robot.start_server()
        held = drift(robot)
        assert held < 1e-3, f"gravity comp should hold the arm still, moved {held:.2e} rad"

        # Falling from rest, so the first window only catches the start of the acceleration --
        # compared against the held drift rather than a bare constant, which keeps the margin
        # meaningful whatever the arm weighs.
        robot.enter_zero_torque_idle()
        falling = drift(robot)
        assert falling > 5e-3 and falling > 10 * held, (
            f"zero torque should let the arm fall: moved {falling:.2e} rad vs {held:.2e} held"
        )

        # The way back. Asserted as state rather than motion on purpose: the sim's gravity comp
        # cancels gravity but adds no damping term, so an arm that was already moving coasts at
        # roughly constant velocity instead of stopping. Position alone therefore cannot show the
        # switch, and a drift-based check here would be testing something the sim does not do.
        # (A real chain does settle: enter_gravity_comp_idle also sets kd = grav_comp_kd.)
        robot.enable_gravity_comp()
        assert robot._zero_torque is False, "re-enabling gravity comp should leave zero-torque mode"
    finally:
        robot.close()


class _CanChain:
    """``DMChainCanInterface`` as the dying loop sees it: a thread that sends a stored frame only while running,
    and ``release_and_stop``, which stops that thread and then writes the release itself."""

    def __init__(self) -> None:
        self.running = True
        self.stored: list = []  # set_commands only stores; nothing is sent once running is False
        self.released: list = []

    def __len__(self) -> int:
        return N_MOTORS

    def set_commands(self, torques: Any, **gains: Any) -> None:
        self.stored.append((torques, gains))

    def release_and_stop(self, kd: np.ndarray) -> None:
        self.running = False
        self.released.append(np.array(kd))


def _dying_robot(chain: Any) -> Any:
    robot = _bare_robot()
    robot.enter_gravity_comp_idle()
    robot._release_kd = robot._kd.copy()  # as __init__ snapshots it
    robot.motor_chain = chain
    robot._stop_event = threading.Event()
    return robot


def _die_of_too_large_torques(robot: Any) -> None:
    def too_large(_state: Any) -> np.ndarray:
        raise RuntimeError("too large torques")

    robot._compute_gravity_compensation = too_large


def _die_of_a_joint_limit_trip(robot: Any) -> None:
    """The real in-loop check, which stops the chain itself before it raises."""
    robot._joint_limits = np.tile([-1.0, 1.0], (N_MOTORS, 1))
    robot._compute_gravity_compensation = lambda _state: np.zeros(N_MOTORS)

    def read_out_of_limits(_torques: Any, _commands: Any) -> None:
        robot._joint_state = SimpleNamespace(pos=np.full(N_MOTORS, 3.0), vel=np.zeros(N_MOTORS), timestamp=0.0)
        robot._check_current_qpos_in_joint_limits()

    robot._update_joint_state = read_out_of_limits


@pytest.mark.parametrize(
    "die, error",
    [(_die_of_too_large_torques, "too large torques"), (_die_of_a_joint_limit_trip, "Joint limit violation")],
    ids=["chain-still-running", "joint-limit-trip"],
)
def test_a_dead_control_loop_releases_the_motors_and_stops_the_chain(die: Any, error: str) -> None:
    """When ``update()`` raises, the chain must not go on replaying the loop's last command.

    Its CAN thread resends whatever it last got until told to stop, gravity torque included, and that
    keeps the motors' own comm timeout from firing. So the dying loop stops it and has the release written
    directly, which also covers a joint-limit trip, where the chain is already stopped and a stored frame
    would never be sent. Then it still raises.
    """
    chain = _CanChain()
    robot = _dying_robot(chain)
    die(robot)
    with pytest.raises(RuntimeError, match=error):
        robot.start_server()

    assert chain.running is False, "the chain thread would keep resending the last frame"
    assert len(chain.released) == 1, "the release must be written directly, not stored for a stopped thread"
    np.testing.assert_array_equal(chain.released[0], np.full(N_MOTORS, 5.0))


def test_a_chain_that_stops_while_the_loop_waits_is_not_updated_again() -> None:
    """Waiting for the next feedback round must not end in one more update on the dead chain's last frame."""
    chain = SimpleNamespace(running=True, set_commands=lambda *_args, **_gains: None)

    def stop_instead_of_publishing(_timeout: float) -> bool:
        chain.running = False
        return False

    chain.wait_for_new_state = stop_instead_of_publishing
    robot = _dying_robot(chain)
    updates = []
    robot.update = lambda: updates.append(1)
    with pytest.raises(RuntimeError, match="motor chain is not running"):
        robot.start_server()

    assert len(updates) == 2, "start_server updates once before the loop and once in it"


def test_a_chain_without_a_direct_release_gets_the_frame_while_it_still_runs() -> None:
    """Sim and EtherCAT chains have no ``release_and_stop``: the frame is handed over before the chain stops."""
    sent = []
    chain = SimpleNamespace(running=True)
    chain.set_commands = lambda torques, **gains: sent.append((torques, gains, chain.running))
    robot = _dying_robot(chain)
    _die_of_too_large_torques(robot)
    with pytest.raises(RuntimeError, match="too large torques"):
        robot.start_server()

    assert chain.running is False
    torques, gains, was_running = sent[-1]
    assert was_running, "the release frame must be handed over before the chain is stopped"
    assert np.array_equal(torques, np.zeros(N_MOTORS))
    # Release: no position target and no stiffness (both default to zero), damping only.
    assert list(gains) == ["kd"] and np.array_equal(gains["kd"], np.full(N_MOTORS, 5.0))


@pytest.mark.parametrize(
    "zero_kd",
    [lambda robot: robot.zero_torque_mode(), lambda robot: robot.update_kp_kd(robot._kp, np.zeros(N_MOTORS))],
    ids=["zero_torque_mode", "update_kp_kd"],
)
def test_the_release_damps_with_the_configured_kd_even_after_kd_was_zeroed(zero_kd: Any) -> None:
    # minimum_gello's leader and zero_torque_mode() zero the live kd; a release with it would not damp at all.
    chain = _CanChain()
    robot = _dying_robot(chain)
    zero_kd(robot)
    assert not np.any(robot._kd)
    _die_of_too_large_torques(robot)
    with pytest.raises(RuntimeError):
        robot.start_server()
    np.testing.assert_array_equal(chain.released[0], np.full(N_MOTORS, 5.0))


class _ReleasingFakeChain(_FakeChain):
    """A motionless chain that records ``release_and_stop``, for a robot built through ``get_yam_robot``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, joint6_motor=0.0, **kwargs)
        self.released: list = []

    def release_and_stop(self, kd: np.ndarray) -> None:
        self.running = False
        self.released.append(np.array(kd))


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_robot_built_through_init_releases_with_its_configured_kd(monkeypatch: pytest.MonkeyPatch) -> None:
    # The tests above build the robot with __new__ and set _release_kd by hand; this one pins the snapshot
    # __init__ takes. Without it the handler dies on AttributeError before the release, leaving the chain running.
    monkeypatch.setattr(get_robot, "DMChainCanInterface", _ReleasingFakeChain)
    robot = get_yam_robot(arm_type=ArmType.YAM, gripper_type=GripperType.NO_GRIPPER)
    chain = robot.motor_chain
    configured_kd = robot._kd.copy()
    assert np.any(configured_kd)
    robot.zero_torque_mode()  # zeroes the live kd; the release must still damp
    _die_of_too_large_torques(robot)
    robot._server_thread.join(timeout=5.0)

    assert not robot._server_thread.is_alive()
    assert chain.running is False
    assert len(chain.released) == 1
    np.testing.assert_array_equal(chain.released[0], configured_kd)
    robot.close()


@pytest.mark.parametrize(
    "call",
    [
        lambda robot: robot.command_joint_pos(np.zeros(N_MOTORS)),
        lambda robot: robot.command_joint_state({"pos": np.zeros(N_MOTORS), "vel": np.zeros(N_MOTORS)}),
        lambda robot: robot.get_joint_pos(),
        lambda robot: robot.get_observations(),
    ],
    ids=["command_joint_pos", "command_joint_state", "get_joint_pos", "get_observations"],
)
def test_after_the_loop_died_the_public_api_raises_instead_of_freezing(call: Any) -> None:
    # Otherwise commands are dropped and observations keep the last pose, which looks like a robot standing still.
    robot = _dying_robot(_CanChain())
    _die_of_too_large_torques(robot)
    with pytest.raises(RuntimeError):
        robot.start_server()
    with pytest.raises(RuntimeError, match="control loop died") as info:
        call(robot)
    assert str(info.value.__cause__) == "too large torques"
