"""set_timeout.py's CLI against fake CAN interfaces: what each invocation writes to the motors' TIMEOUT."""

import builtins
from types import SimpleNamespace

import pytest
import tyro

from i2rt.motor_config_tool import set_timeout


@pytest.fixture
def bus(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace every CAN touch with a fake; record the register writes, the Flash saves and the bus opens."""
    rec = SimpleNamespace(writes=[], saves=[], opened=0)
    fake = SimpleNamespace(motor_off=lambda _mid: None, close=lambda: None, try_receive_message=lambda _mid: None)

    def open_bus(**_: object) -> SimpleNamespace:
        rec.opened += 1
        return fake

    monkeypatch.setattr(set_timeout, "RawCanInterface", open_bus)
    monkeypatch.setattr(set_timeout, "DMSingleMotorCanInterface", lambda **_: fake)
    monkeypatch.setattr(set_timeout, "get_special_message_response", lambda *_: None)
    monkeypatch.setattr(set_timeout, "save_to_memory", lambda _bus, mid, reg: rec.saves.append((mid, reg)))
    monkeypatch.setattr(
        set_timeout, "write_special_message", lambda _bus, mid, reg, value: rec.writes.append((mid, reg, value))
    )
    monkeypatch.setattr(set_timeout.time, "sleep", lambda _: None)
    return rec


def _answer(monkeypatch: pytest.MonkeyPatch, reply: str | None) -> list[str]:
    """Answer the y/N prompt with `reply` (None: empty stdin); return the prompts asked."""
    asked: list[str] = []

    def fake_input(prompt: str) -> str:
        asked.append(prompt)
        if reply is None:
            raise EOFError
        return reply

    monkeypatch.setattr(builtins, "input", fake_input)
    return asked


def test_a_bare_run_sets_the_timeout_rather_than_disabling_it(
    bus: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _answer(monkeypatch, "n")
    tyro.cli(set_timeout.main, args=[])
    assert bus.writes == [(mid, "timeout", 8000) for mid in range(1, 8)]
    assert bus.saves == [(mid, "timeout") for mid in range(1, 8)]
    assert asked == [], "setting the failsafe needs no confirmation"


def test_an_explicit_timeout_flag_sets_it_too(bus: SimpleNamespace) -> None:
    tyro.cli(set_timeout.main, args=["--timeout", "--motor-id", "2"])
    assert bus.writes == [(2, "timeout", 8000)] and bus.saves == [(2, "timeout")]


def test_disabling_the_timeout_takes_the_flag_and_a_yes(bus: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _answer(monkeypatch, "y")
    tyro.cli(set_timeout.main, args=["--no-timeout", "--motor-id", "3"])
    assert len(asked) == 1
    assert bus.writes == [(3, "timeout", 0)] and bus.saves == [(3, "timeout")]


@pytest.mark.parametrize("reply", ["n", "", None], ids=["no", "enter", "empty-stdin"])
def test_disabling_without_a_yes_aborts_before_the_bus_is_opened(
    bus: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, reply: str | None
) -> None:
    _answer(monkeypatch, reply)
    with pytest.raises(SystemExit, match="aborted"):
        tyro.cli(set_timeout.main, args=["--no-timeout"])
    assert bus.opened == 0 and bus.writes == [] and bus.saves == []
