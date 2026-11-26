"""Remote FlashRT cache lifecycle and timing, with fake robot/camera IO."""
import pytest

from test_cartesian_client import client, harness, metadata


def remote_policy(monkeypatch, *, precision="bf16"):
    factory = client.websocket_client_policy.WebsocketClientPolicy

    def connect(*args):
        policy = factory(*args)
        policy.get_server_metadata = lambda: metadata(
            action_horizon=15, server="flashrt_droid_cartesian", precision=precision,
            cache_frames=2, action_shape=[15, 8])
        infer = policy.infer

        def request(observation):
            result = infer(observation)
            return dict(result, server_timing={"infer_ms": 72.0}, reused=False)

        policy.infer = request
        return policy

    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", connect)


def test_remote_h15_first_packet_resets_cache_and_preserves_timing(monkeypatch):
    args, events, requests, sent, *_ = harness(monkeypatch, horizon=15)
    remote_policy(monkeypatch)
    args.policy_expected_precision = "bf16"
    client.run(args)
    assert requests[0]["reset"] is True
    assert "reset" not in requests[1]
    assert "force_refresh" not in requests[0]
    assert sent[0].actions.shape == (15, 8)
    response = next(e for e in events if e["event"] == "cartesian_policy_response")
    assert response["server_infer_ms"] == 72.0
    assert response["policy_reused"] is False
    assert response["request_round_trip_ms"] == pytest.approx(110.0)
    assert response["client_minus_server_ms"] == pytest.approx(38.0)


def test_force_refresh_is_explicit_for_every_flashrt_packet(monkeypatch):
    args, _, requests, *_ = harness(monkeypatch, horizon=15, preview=True)
    remote_policy(monkeypatch)
    args.policy_force_refresh = True
    client.run(args)
    assert all(obs["force_refresh"] is True for obs in requests)
    assert requests[0]["reset"] is True and "reset" not in requests[1]


def test_wrong_remote_precision_fails_before_robot_or_cameras(monkeypatch):
    lifecycle = []
    args, _, _, sent, *_ = harness(monkeypatch, horizon=15, lifecycle=lifecycle)
    remote_policy(monkeypatch, precision="int8")
    args.policy_expected_precision = "bf16"
    with pytest.raises(ValueError, match="precision"):
        client.run(args)
    assert "controller_subscribe" not in lifecycle
    assert not sent


def test_plain_policy_requests_keep_existing_wire_fields(monkeypatch):
    args, _, requests, *_ = harness(monkeypatch, horizon=15)
    client.run(args)
    assert all("reset" not in obs and "force_refresh" not in obs for obs in requests)


@pytest.mark.parametrize("timing", [None, {}, {"infer_ms": True}, {"infer_ms": float("nan")}])
def test_absent_or_malformed_remote_timing_does_not_change_actions(timing):
    info = client.policy_response_diagnostics({"server_timing": timing}, 50.0)
    assert info["server_infer_ms"] is None
    assert info["policy_reused"] is None
    assert info["request_round_trip_ms"] == 50.0
