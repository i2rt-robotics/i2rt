"""A consumer that waits for a new feedback round never reads the same round twice.

``MotorChainRobot.start_server`` used to pace itself with a fixed 1 ms sleep. Whenever the CAN loop
ran late by more than that -- a preempted thread is enough -- the control loop ran again on the frame
it had already used, and everything it records per update (joint state, the motor command) came out
twice under one timestamp. Waiting on the chain's round counter ties one update to one round.

The chain is constructed without ``__init__`` because opening a CAN socket is the one thing these
tests must not do.
"""

import threading
import time

import numpy as np

from i2rt.motor_drivers.dm_driver import DMChainCanInterface, MotorCmd
from i2rt.motor_drivers.utils import FeedbackFrameInfo

MOTOR_LIST = [(0x01, "DM4340"), (0x02, "DM4310")]
LATE_EVERY = 20  # every 20th round the CAN loop comes back late
LATE_S = 0.01  # ten times the old fixed sleep


class _Interface:
    def set_control(self, motor_id: int, **_: object) -> FeedbackFrameInfo:
        time.sleep(0.0005)
        return FeedbackFrameInfo(motor_id, "0x1", "", 0.0, 0.0, 0.0, 30.0, 30.0)


class _Rate:
    def __enter__(self) -> "_Rate":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def track(self) -> None:
        return None


def _chain() -> DMChainCanInterface:
    chain = object.__new__(DMChainCanInterface)
    chain.motor_list = MOTOR_LIST
    chain.motor_interface = _Interface()
    chain.motor_offset = np.zeros(len(MOTOR_LIST))
    chain.motor_direction = np.ones(len(MOTOR_LIST))
    chain.absolute_positions = None
    chain.state = None
    chain._feedback_time = None
    chain.state_lock = threading.Lock()
    chain._new_state = threading.Condition(chain.state_lock)
    chain.command_lock = threading.Lock()
    chain.same_bus_device_lock = threading.Lock()
    chain.same_bus_device_driver = None
    chain.commands = [MotorCmd(0.0, 0.0, 0.0, 0.0, 0.0) for _ in MOTOR_LIST]
    chain.enable_auto_recovery = False
    chain.running = True
    chain._loop_sleep_s = 0.0005
    chain._report_interval = 1e9
    chain._rate_recorder = _Rate()
    return chain


def _run(chain: DMChainCanInterface, updates: int) -> list:
    """Read ``updates`` times, waiting like the control loop does, against a CAN loop that is late now and then."""
    send = chain._set_commands

    def sometimes_late(commands: list) -> list:
        feedback = send(commands)
        chain._loop_sleep_s = LATE_S if (chain.state_seq + 1) % LATE_EVERY == 0 else 0.0005
        return feedback

    chain._set_commands = sometimes_late
    loop = threading.Thread(target=chain._set_torques_and_update_state)
    loop.start()
    try:
        while chain.state is None:
            time.sleep(0.001)
        rounds = []
        for _ in range(updates):
            chain.read_states()
            rounds.append(chain.read_seq)
            assert chain.wait_for_new_state(1.0)
        return rounds
    finally:
        chain.running = False
        loop.join()


def test_waiting_for_a_new_round_never_reads_one_twice() -> None:
    rounds = _run(_chain(), 300)
    assert len(set(rounds)) == len(rounds)


def test_wait_times_out_when_no_round_lands() -> None:
    chain = _chain()
    chain.state = [FeedbackFrameInfo(m, "0x1", "", 0.0, 0.0, 0.0, 30.0, 30.0) for m, _ in MOTOR_LIST]
    chain.absolute_positions = np.zeros(len(MOTOR_LIST))
    chain._feedback_time = np.zeros(len(MOTOR_LIST))
    chain.read_states()
    assert chain.wait_for_new_state(0.01) is False


def test_another_reader_does_not_hide_a_round_from_the_waiter() -> None:
    chain = _chain()
    frame = [FeedbackFrameInfo(m, "0x1", "", 0.0, 0.0, 0.0, 30.0, 30.0) for m, _ in MOTOR_LIST]
    chain._feedback_time = np.zeros(len(MOTOR_LIST))
    chain._publish(frame)
    chain.read_states()  # the control loop reads round 1
    chain._publish(frame)  # round 2 lands
    other = threading.Thread(target=chain.read_states)  # and a gripper sampler reads it first
    other.start()
    other.join()
    assert chain.wait_for_new_state(0.01), "round 2 was read by another thread only; the control loop still owes it"


def test_a_frame_keeps_its_arrival_time_while_the_next_round_is_on_the_bus() -> None:
    chain = _chain()
    round_two_started, finish = threading.Event(), threading.Event()
    calls = []

    class _Paused(_Interface):
        def set_control(self, motor_id: int, **kwargs: object) -> FeedbackFrameInfo:
            calls.append(motor_id)
            if len(calls) == len(MOTOR_LIST) + 2:  # round two: motor 1 has answered, motor 2 has not
                round_two_started.set()
                finish.wait(1.0)
            return super().set_control(motor_id, **kwargs)

    chain.motor_interface = _Paused()
    chain._loop_sleep_s = 0.05
    loop = threading.Thread(target=chain._set_torques_and_update_state)
    loop.start()
    try:
        assert chain.wait_for_new_state(1.0)
        first = [m.timestamp for m in chain.read_states()]
        assert round_two_started.wait(1.0)
        assert [m.timestamp for m in chain.read_states()] == first
    finally:
        chain.running = False
        finish.set()
        loop.join()
