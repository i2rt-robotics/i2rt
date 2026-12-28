"""The single-motor PD example has to get past chain bring-up and command the motor it was pointed at.

It used to hand ``DMChainCanInterface`` its ``--can_receive_mode`` flag as the *string* argparse
produced. The driver calls ``receive_mode.get_receive_id(...)`` on the first reply, so the example
sent ENABLE to the motor and then died with ``AttributeError: 'str' object has no attribute
'get_receive_id'`` -- with the default flag value as much as with an explicit one. Nothing caught
it because nothing ran it.

The example lives outside the package, so it is loaded by path. A fake python-can bus stands in for
the socket and answers every frame the way an enabled motor does, which leaves the whole real
driver (``DMChainCanInterface``, ``DMSingleMotorCanInterface``, ``CanInterface``) under test. No CAN
bus and no terminal are needed: the curses screen is a stub that presses the keys.
"""

import curses
import importlib.util
import pathlib
import time
from collections import deque
from typing import Any, Callable, Deque, Iterator, List, Optional, Tuple

import can
import pytest
import tyro

from i2rt.motor_drivers import can_interface
from i2rt.motor_drivers.utils import DM_ENABLE, MotorType, ReceiveMode, pack_mit, unpack_mit_feedback

_EXAMPLE_PATH = (
    pathlib.Path(__file__).resolve().parents[3]
    / "examples"
    / "single_motor_position_pd_control"
    / "single_motor_position_pd_control.py"
)
_spec = importlib.util.spec_from_file_location("single_motor_position_pd_control", _EXAMPLE_PATH)
assert _spec is not None and _spec.loader is not None
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)

# state nibble 1 (enabled), mid-scale position / velocity / torque codes, MOS 36 C, rotor 41 C
_FEEDBACK_PAYLOAD = bytes([0x80, 0x00, 0x80, 0x08, 0x00, 36, 41])


class _MotorBus:
    """A python-can bus with one enabled motor on it: every frame sent is answered at once."""

    channel_info = "fake"
    state = can.BusState.ACTIVE

    def __init__(self, receive_mode: ReceiveMode) -> None:
        self._receive_mode = receive_mode
        self._replies: Deque[can.Message] = deque()
        self.sent: List[Tuple[int, bytes]] = []

    def send(self, msg: can.Message, timeout: Optional[float] = None) -> None:
        self.sent.append((msg.arbitration_id, bytes(msg.data)))
        motor_id = msg.arbitration_id
        self._replies.append(
            can.Message(
                arbitration_id=self._receive_mode.get_receive_id(motor_id),
                data=bytes([0x10 | motor_id]) + _FEEDBACK_PAYLOAD,
                is_extended_id=False,
            )
        )

    def recv(self, timeout: Optional[float] = None) -> Optional[can.Message]:
        return self._replies.popleft() if self._replies else None

    def shutdown(self) -> None:
        pass


class _Screen:
    """The curses window ``main`` draws on. Presses RIGHT once, then ``q`` once ``ready`` says so."""

    def __init__(self, ready: Callable[[], bool]) -> None:
        self._ready = ready
        self._pressed_right = False
        self._deadline = time.monotonic() + 5.0

    def getch(self) -> int:
        if not self._pressed_right:
            self._pressed_right = True
            return curses.KEY_RIGHT
        if self._ready() or time.monotonic() > self._deadline:
            return ord("q")
        return -1

    def nodelay(self, flag: bool) -> None:
        pass

    def timeout(self, delay: int) -> None:
        pass

    def erase(self) -> None:
        pass

    def refresh(self) -> None:
        pass

    def addstr(self, y: int, x: int, text: str) -> None:
        pass


@pytest.fixture
def chains(monkeypatch: pytest.MonkeyPatch) -> Iterator[List[Any]]:
    """Every chain the example builds, closed afterwards: its control thread is not a daemon."""
    built: List[Any] = []
    real_chain = example.DMChainCanInterface

    def build(*args: Any, **kwargs: Any) -> Any:
        chain = real_chain(*args, **kwargs)
        built.append(chain)
        return chain

    monkeypatch.setattr(example, "DMChainCanInterface", build)
    monkeypatch.setattr(curses, "curs_set", lambda visibility: None)
    yield built
    for chain in built:
        chain.close()


@pytest.mark.parametrize(
    ("argv", "receive_mode"),
    [
        (["--channel", "can1", "--motor_id", "1", "--kd", "5"], ReceiveMode.p16),  # the README's own line
        (["--motor-id", "3", "--motor-type", "DM4310", "--can-receive-mode", "same"], ReceiveMode.same),
    ],
)
def test_example_brings_the_motor_up_and_commands_the_keyed_target(
    monkeypatch: pytest.MonkeyPatch, chains: List[Any], argv: List[str], receive_mode: ReceiveMode
) -> None:
    args = tyro.cli(example.Args, args=argv)
    assert args.can_receive_mode is receive_mode

    bus = _MotorBus(receive_mode)
    monkeypatch.setattr(can_interface, "open_can_bus", lambda *_args, **_kwargs: bus)

    # What one RIGHT press has to put on the wire: the position the motor reported plus one step,
    # under the gains from the command line, and nothing else -- no velocity, no feedforward torque.
    const = MotorType.get_motor_constants(args.motor_type)
    reported = unpack_mit_feedback(bytes([0x10 | args.motor_id]) + _FEEDBACK_PAYLOAD, const).position
    keyed = (args.motor_id, bytes(pack_mit(reported + args.step, 0.0, args.kp, args.kd, 0.0, const)))

    example.main(_Screen(ready=lambda: keyed in bus.sent), args)

    assert bus.sent[0] == (args.motor_id, DM_ENABLE)
    assert keyed in bus.sent, "the RIGHT key's target never reached the motor"
    assert {arbitration_id for arbitration_id, _ in bus.sent} == {args.motor_id}
