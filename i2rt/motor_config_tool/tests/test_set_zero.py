"""set_zero.py's CLI against a fake motor interface: which motors each invocation re-zeros."""

from types import SimpleNamespace

import pytest
import tyro

from i2rt.motor_config_tool import set_zero


@pytest.fixture
def zeroed(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace the CAN interface with a fake motor; return the ids whose zero was written to Flash."""
    written: list[int] = []
    fake = SimpleNamespace(
        motor_on=lambda *_: None,
        set_control=lambda *_: SimpleNamespace(position=0.0),
        save_zero_position=written.append,
        clean_error=lambda _id: None,
        close=lambda: None,
    )
    monkeypatch.setattr(set_zero, "DMSingleMotorCanInterface", lambda **_: fake)
    monkeypatch.setattr(set_zero.time, "sleep", lambda _: None)
    return written


def test_a_bare_run_zeros_nothing(zeroed: list[int]) -> None:
    with pytest.raises(SystemExit):
        tyro.cli(set_zero.main, args=[])
    assert zeroed == []


def test_motor_id_zeros_exactly_that_motor(zeroed: list[int]) -> None:
    tyro.cli(set_zero.main, args=["--channel", "can0", "--motor_id", "3"])
    assert zeroed == [3]


def test_a_motor_that_does_not_answer_fails_the_run(monkeypatch: pytest.MonkeyPatch, zeroed: list[int]) -> None:
    closed = []
    fake = set_zero.DMSingleMotorCanInterface()
    fake.close = lambda: closed.append(True)

    def no_answer(*_: object) -> None:
        raise AssertionError("motor 3 did not respond")

    fake.motor_on = no_answer
    with pytest.raises(AssertionError, match="did not respond"):
        tyro.cli(set_zero.main, args=["--motor_id", "3"])
    assert zeroed == [] and closed == [True], "nothing is written and the bus is still closed"
