"""Set a motor's current position as its zero position.

Two things the naive sequence gets wrong, both fixed here:

- **The read-back has to be retried.** The motor does not report the new zero on the very next
  frame after the Flash write, so a read issued immediately still returns the *old* position and
  the tool looks like it did nothing. (``save_zero_position``'s own check has the same problem and
  additionally passes a frame id where a motor id belongs, so it rarely prints anything.) The
  verdict is on the *shift* rather than on landing at zero, because a joint zeroed against a
  mechanical stop springs back once torque is removed.
- **The error state has to be cleared.** Zeroing is usually done *because* a motor faulted, and a
  latched error survives the write -- so the motor is left refusing to run right after a
  successful zero. Clearing it (0xFB) also disables the motor, so it is brought back up and read
  once more to confirm: ``set_control`` raises on the error bits, so a clean read means ready.
"""

import time

import tyro

from i2rt.motor_drivers.dm_driver import ControlMode, DMSingleMotorCanInterface, MotorType, ReceiveMode


def _read_position(interface: DMSingleMotorCanInterface, motor_id: int, motor_type: str) -> float:
    """Read a motor's position by sending it an all-zero MIT command."""
    return interface.set_control(motor_id, motor_type, 0, 0, 0, 0, 0).position


def main(
    motor_id: int,
    channel: str = "can0",
    motor_type: str = MotorType.DM4310,
    settle: float = 0.2,
    attempts: int = 5,
    tolerance: float = 0.01,
    receive_mode: ReceiveMode = ReceiveMode.p16,
) -> None:
    """Set a motor's current position as its zero position, then verify it and clear its error.

    Args:
        motor_id: CAN id to zero, one motor per run: the zero is written to Flash, so there is no default.
        channel: CAN channel, or ``ecat:<nic>`` for motors behind an EtherCAT-to-CAN board.
        motor_type: Motor type, which sets the scale the reported position is decoded with -- a
            wrong type makes the read-back silently mis-scaled.
        settle: Seconds to wait between read-back attempts.
        attempts: Read-back attempts before reporting that the zero did not take.
        tolerance: Position shift, in rad, that counts as the zero having landed.
        receive_mode: The id the motors reply on: ``p16`` (MASTER_ID = ID + 16, the i2rt default)
            or ``same`` (MASTER_ID == ID). Ignored on ``ecat:<nic>``, which always uses ``same``.
    """
    interface = DMSingleMotorCanInterface(
        channel=channel, bustype="socketcan", control_mode=ControlMode.MIT, receive_mode=receive_mode
    )
    try:
        print("#" * 30)
        print(f"processing motor {motor_id}")
        interface.motor_on(motor_id, motor_type)
        before = _read_position(interface, motor_id, motor_type)
        print(f"current position: {before}")

        interface.save_zero_position(motor_id)
        print("set zero .....")

        # Judge by the *shift*, not by the position landing on zero: a joint resting against a
        # mechanical stop springs back once torque is removed, so a correctly zeroed motor can
        # legitimately read a couple of tenths off. What a failed write looks like is a
        # read-back identical to the value from before it.
        position = before
        for _ in range(attempts):
            time.sleep(settle)
            position = _read_position(interface, motor_id, motor_type)
            if abs(position - before) > tolerance:
                break
        if abs(position - before) > tolerance:
            verdict = "ok"
        else:
            verdict = f"unchanged after {attempts} reads -- already at zero, or the write did not take"
        print(f"after set to zero position, current position: {position} ({verdict})")

        # 0xFB clears the error but leaves the motor disabled, so bring it back up -- otherwise
        # the next command gets "disabled" and the tool has traded one fault for another.
        interface.clean_error(motor_id)
        interface.motor_on(motor_id, motor_type)
        # A read that returns at all means the error bits are clear: set_control raises on them.
        _read_position(interface, motor_id, motor_type)
        print("error state cleared, motor enabled")
    finally:
        interface.close()


if __name__ == "__main__":
    tyro.cli(main)
