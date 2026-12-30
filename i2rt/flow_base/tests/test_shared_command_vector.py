"""The base and the rail write one command vector: a stop written by either must survive the other's update.

Each writer reads the vector to keep the other's velocities, then writes it back. If that read and write are
not one critical section, a stop landing between them is overwritten with the stale value. The tests force
that interleaving: the chain's lock runs a hook (the other writer's stop) the first time it is released.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np

from i2rt.flow_base import flow_base_controller as fbc
from i2rt.flow_base import linear_rail_controller as lrc
from i2rt.motor_drivers.dm_driver import MotorCmd

NUM_BASE = 8
RAIL = NUM_BASE  # the rail motor follows the eight base motors on one chain


class HookedLock:
    """An RLock that runs ``hook`` once, right after the first release that follows arming it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.hook: Callable[[], None] | None = None

    def __enter__(self) -> HookedLock:
        self._lock.acquire()
        return self

    def __exit__(self, *_: Any) -> None:
        self._lock.release()
        hook, self.hook = self.hook, None
        if hook is not None:
            hook()


class SharedChain:
    """``DMChainCanInterface.set_commands`` as far as this matters: one MotorCmd list, swapped under the lock."""

    def __init__(self) -> None:
        self.motor_list = [[i + 1, "DM4310"] for i in range(NUM_BASE + 1)]
        self.command_lock = HookedLock()
        self.commands = [MotorCmd() for _ in self.motor_list]

    def __len__(self) -> int:
        return len(self.motor_list)

    def set_commands(
        self, torques: Any, pos: Any = None, vel: Any = None, kp: Any = None, kd: Any = None, get_state: bool = True
    ) -> None:
        commands = [MotorCmd(vel=0.0 if vel is None else float(vel[i])) for i in range(len(self))]
        with self.command_lock:
            self.commands = commands

    @property
    def vel(self) -> np.ndarray:
        return np.array([c.vel for c in self.commands])


def _base_and_rail() -> tuple[SharedChain, Any, lrc.SingleMotorControlInterface]:
    chain = SharedChain()
    base = fbc.VehicleMotorController.__new__(fbc.VehicleMotorController)  # skip the motor bring-up
    base.motor_interface, base.num_casters, base.homing_check_callback = chain, 4, None
    return chain, base, lrc.SingleMotorControlInterface(chain, RAIL)


def _drive(base: Any, speed: float) -> None:
    base.set_velocities({"steer_vel": np.zeros(4), "drive_vel": np.full(4, speed)})


def test_a_neutral_landing_inside_a_rail_write_is_not_undone() -> None:
    # The crash path: the base control loop dies and set_neutral() runs while a rail command is in flight.
    chain, base, rail = _base_and_rail()
    _drive(base, 3.1)
    chain.command_lock.hook = base.set_neutral
    rail.set_velocity(2.0)
    np.testing.assert_allclose(chain.vel[1:NUM_BASE:2], 0.0, err_msg="the rail write put the wheels back to 3.1")


def test_a_rail_stop_landing_inside_a_base_write_is_not_undone() -> None:
    # The NaN rail path: LinearRailController writes 0 to the rail while a base cycle is in flight.
    chain, base, rail = _base_and_rail()
    rail.set_velocity(2.0)
    chain.command_lock.hook = lambda: rail.set_velocity(0.0)
    _drive(base, 1.0)
    assert chain.vel[RAIL] == 0.0, "the base write put the rail back to 2.0"
    np.testing.assert_allclose(chain.vel[1:NUM_BASE:2], 1.0)
