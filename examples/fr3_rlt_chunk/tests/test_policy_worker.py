"""Serving adapter tests with in-memory model replies; no devices or sockets."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from examples.fr3_rlt_chunk.chunk_rollout import PolicyWorker


IDENTITY = {"rlt_source_id": "base-test", "rlt_token_id": "token-test"}
WORKSPACE = {"xyz_min_m": np.array([.2, -.3, .1]), "xyz_max_m": np.array([.8, .3, .5])}


def pose(length, x=.46):
    return np.tile([x, .12, .25, 0., 0., 0., 1., .35], (length, 1)).astype(np.float32)


def wait_for(predicate):
    deadline = time.monotonic()+5
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError("Worker did not respond")
        time.sleep(.005)


def make_worker(monkeypatch, *, ready=False, meta_change=None, missing_feature=False):
    from openpi_client import websocket_client_policy
    from examples.fr3_rlt_chunk.algorithm import ChunkPolicy

    calls = {"loaded": 0, "predicted": 0, "observations": []}
    class Frozen:
        def __init__(self, host, port): pass
        def get_server_metadata(self):
            meta = dict(initialization_model="pi05_base", action_horizon=50,
                        rlt_features_ready=True, **IDENTITY)
            meta.update(meta_change or {})
            return meta
        def infer(self, observation):
            calls["observations"].append(observation)
            reply = {"actions": pose(50)}
            if not missing_feature:
                reply["z_rl"] = np.full(2048, observation["image_sequence"], np.float32)
            return reply
    class Direct:
        version = 19
        def __init__(self): self.ready = ready
        def predict(self, z, p, ref, **kwargs):
            assert z.shape == (2048,) and p.shape == (30,) and ref.shape == (10, 8)
            calls["predicted"] += 1
            return pose(10, .51)
    def load(path, *, expected_contract):
        assert expected_contract == IDENTITY
        calls["loaded"] += 1
        return Direct()
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", Frozen)
    monkeypatch.setattr(ChunkPolicy, "load", load)
    args = SimpleNamespace(policy_host="offline", policy_port=0, seed=42, actor="in-memory", eval=False)
    worker = PolicyWorker(args, WORKSPACE, IDENTITY)
    wait_for(lambda: worker.metadata is not None or worker.error is not None)
    return worker, calls


def request(worker, *, episode=1, critical=True, purpose="motion", sequence=3):
    req = dict(episode=episode, critical=critical, purpose=purpose,
               obs={"image_sequence": sequence}, proprio=np.zeros(30))
    worker.requests.put_nowait(req)
    wait_for(lambda: not worker.results.empty() or worker.error is not None)
    if worker.error: raise worker.error
    return worker.results.get_nowait()


@pytest.mark.parametrize("ready,critical,purpose,source,x", [
    (False, True, "motion", "BASE", .46),
    (True, True, "motion", "RL", .51),
    (True, False, "motion", "BASE", .46),
    (True, True, "terminal", "BASE", .46),
])
def test_direct_selection_readiness_and_fresh_features(monkeypatch, ready, critical, purpose, source, x):
    worker, calls = make_worker(monkeypatch, ready=ready)
    try:
        result = request(worker, critical=critical, purpose=purpose)
        assert result["source"] == source
        np.testing.assert_allclose(result["actions"][:, 0], x)
        np.testing.assert_array_equal(result["z_rl"], np.full(2048, 3))
        second = request(worker, episode=2, critical=critical, purpose=purpose, sequence=7)
        np.testing.assert_array_equal(second["z_rl"], np.full(2048, 7))
        assert calls["loaded"] == 2  # immutable selection within an episode; refresh at its boundary
        assert calls["predicted"] == (2 if source == "RL" else 0)
    finally:
        worker.stop.set(); worker.thread.join(1)


def test_metadata_mismatch_cannot_send_or_generate_actions(monkeypatch):
    worker, calls = make_worker(monkeypatch, meta_change={"action_horizon": 15})
    try:
        wait_for(lambda: worker.error is not None)
        assert "identity mismatch" in str(worker.error)
        assert not calls["observations"] and worker.results.empty()
    finally:
        worker.stop.set(); worker.thread.join(1)


def test_missing_feature_is_rejected_instead_of_zero_filling(monkeypatch):
    worker, _ = make_worker(monkeypatch, missing_feature=True)
    try:
        with pytest.raises(ValueError, match="real frozen token"):
            request(worker)
        assert worker.results.empty()
    finally:
        worker.stop.set(); worker.thread.join(1)
