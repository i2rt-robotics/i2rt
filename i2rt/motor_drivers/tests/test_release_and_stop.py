"""``DMChainCanInterface.release_and_stop``: stop the chain thread, then write every motor one release frame.

Built without ``__init__``, which opens a CAN socket; only the attributes the method touches are set up.
"""

import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from i2rt.motor_drivers.dm_driver import DMChainCanInterface

MOTOR_LIST = [(0x01, "DM4340"), (0x02, "DM4340"), (0x03, "DM4310")]


def _chain(events: list, thread_running: bool) -> DMChainCanInterface:
    chain = DMChainCanInterface.__new__(DMChainCanInterface)
    chain.channel = "fake"
    chain.motor_list = MOTOR_LIST
    chain.command_lock = threading.RLock()
    chain.running = thread_running

    def loop() -> None:
        while chain.running:
            time.sleep(0.001)
        events.append("thread exited")

    def set_control(**frame: Any) -> None:
        events.append(frame)
        if frame["motor_id"] == 0x02:
            raise AssertionError("motor 2 did not respond")

    chain._control_thread = threading.Thread(target=loop, daemon=True)  # never outlives a failed test
    chain._control_thread.start()
    chain.motor_interface = SimpleNamespace(set_control=set_control)
    return chain


def test_the_thread_is_stopped_before_any_frame_is_written() -> None:
    events: list = []
    chain = _chain(events, thread_running=True)
    chain.release_and_stop(np.array([1.0, 2.0, 3.0]))
    assert chain.running is False
    assert events[0] == "thread exited", "a frame written while the thread still runs would be overwritten"


def test_every_motor_gets_a_damping_only_frame_even_after_one_fails() -> None:
    # The joint-limit and motor-error paths: the chain has already stopped itself, so this is the only send.
    events: list = []
    chain = _chain(events, thread_running=False)
    chain.release_and_stop(np.array([1.0, 2.0, 3.0]))
    frames = [e for e in events if isinstance(e, dict)]
    assert [f["motor_id"] for f in frames] == [0x01, 0x02, 0x03], "motor 2 failing must not skip motor 3"
    for frame, kd in zip(frames, [1.0, 2.0, 3.0], strict=True):
        assert (frame["kp"], frame["torque"], frame["vel"], frame["kd"]) == (0.0, 0.0, 0.0, kd)
