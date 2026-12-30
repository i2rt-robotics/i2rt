"""FlowBaseClient's velocity setters refuse non-finite values in the caller's process, before the clip, and stop."""

from unittest.mock import Mock

import numpy as np
import pytest

from i2rt.flow_base import flow_base_client as fbcl


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan], ids=["inf", "-inf", "nan"])
def test_a_non_finite_velocity_is_refused_not_clipped(monkeypatch: pytest.MonkeyPatch, bad: float) -> None:
    # np.clip turns inf into the limit, which the heartbeat then resends at 50 Hz as a full-speed command.
    monkeypatch.setattr(fbcl.portal, "Client", Mock())
    client = fbcl.FlowBaseClient(with_linear_rail=True)
    moving = np.array([0.1, 0.0, 0.0, 0.01])
    try:
        client.set_target_velocity(moving)
        with pytest.raises(ValueError, match="finite"):
            client.set_target_velocity(np.array([bad, 0.0, 0.0, 0.0]))
        # Zeroed, not kept: the heartbeat resends the stored command, which keeps the server's timeout from firing.
        np.testing.assert_array_equal(client.command["target_velocity"], np.zeros(4))

        client.set_target_velocity(moving)
        with pytest.raises(ValueError, match="finite"):
            client.set_linear_rail_velocity(bad)
        np.testing.assert_array_equal(client.command["target_velocity"], [0.1, 0.0, 0.0, 0.0])  # rail stopped
    finally:
        client.close()
