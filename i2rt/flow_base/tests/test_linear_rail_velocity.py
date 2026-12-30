"""Hardware-free test for the linear rail's velocity entry."""

import math
from unittest.mock import Mock

import pytest

from i2rt.flow_base import flow_base_controller as fbc
from i2rt.flow_base import linear_rail_controller as lrc


def test_a_nan_rail_velocity_stops_the_rail_and_is_rejected() -> None:
    # NaN fails both limit-switch comparisons, so it used to reach the motor past the limits.
    motor = Mock()
    rail = lrc.LinearRailController(motor, auto_home=False)
    rail.brake_on = False
    with pytest.raises(ValueError, match="finite"):
        rail.set_velocity(math.nan)
    motor.set_velocity.assert_called_once_with(0.0)


def test_a_refused_base_half_stops_the_rail_too() -> None:
    # Without the stop, [nan, 0, 0, v] left a moving rail at its last velocity until its next command.
    vehicle = fbc.LinearRailVehicle.__new__(fbc.LinearRailVehicle)  # skip the motor bring-up
    vehicle._control_loop_failed, vehicle.num_dofs, vehicle.linear_rail = False, 3, Mock()
    vehicle.set_linear_rail_velocity = Mock()
    with pytest.raises(ValueError, match="finite"):
        vehicle.set_target_velocity([math.nan, 0.0, 0.0, 0.4])
    vehicle.set_linear_rail_velocity.assert_called_once_with(0.0)
