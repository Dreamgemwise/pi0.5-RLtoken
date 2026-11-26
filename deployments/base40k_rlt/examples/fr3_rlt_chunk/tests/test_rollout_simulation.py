"""Run the real rollout/replay loop with deterministic, hardware-free IO.

Only device/network boundaries and model execution are faked. Ownership,
chunk clocks, freshness checks, camera preprocessing, journals and replay are
the production code. The virtual servo consumes targets at 15 Hz.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from examples.fr3_rlt_chunk.replay import build_transitions, finalized_episode_paths, read_episode, stack_batch
from examples.fr3_rlt_chunk.runtime import CHUNK, DT, PROTOCOL


class Clock:
    def __init__(self):
        self.now = 1000.
        self.callbacks = []

    def time(self): return self.now
    def monotonic(self): return self.now

    def sleep(self, seconds):
        self.now += max(float(seconds), 1e-5)
        for callback in self.callbacks: callback()
        if self.now > 1008.:
            raise AssertionError("Offline rollout failed to finish within eight virtual seconds")


class Controller:
    def __init__(self, clock):
        self.clock, self.packets, self.completed = clock, [], []
        self.active = None
        self.owner, self.epoch, self.session, self.last_id = "hold", 0, 0, 0
        self.reference = np.eye(4)
        self.reference[:3, 3] = [.5, .15, .2]
        self.stopped = True

    def send(self, packet):
        self.packets.append(packet)
        self.session, self.epoch = packet["session_id"], packet["epoch"]
        self.owner, self.last_id = packet["owner"], packet["command_id"]
        if packet["kind"] == "handoff":
            self.stopped = self.owner == "hold"
        elif packet["kind"] == "policy":
            assert self.owner == "policy" and packet["chunk"]["chunk_clock"] == "adoption"
            assert packet["chunk"]["actions_shape"] == [10, 8]
            if self.active is not None:
                assert self.active["rows"] == CHUNK, "The rollout replaced an unfinished chunk"
            self.active = dict(id=packet["command_id"], adopted=self.clock.time(), rows=0,
                               actions=np.frombuffer(packet["chunk"]["actions"], np.float32).reshape(10, 8))
            self.stopped = False
        elif packet["kind"] == "stop":
            self.stopped = True

    def status(self):
        c = dict(version=PROTOCOL, session_id=self.session, epoch=self.epoch, owner=self.owner,
                 last_command_id=self.last_id, stop_latched=False, lease_fresh=True,
                 planner_recovery_count=0, reset_supported=True, reset_state="idle",
                 reference_pose_ee=self.reference.flatten(order="F").tolist(),
                 reference_chart_velocity=[0.]*6, reference_chart_acceleration=[0.]*6,
                 phase_sec=0., adoption_elapsed_sec=0., chunk_clock="adoption")
        status = dict(controller_supported_horizons=[10], controller_mode="cartesian", control_error="",
                      rlt_control=c, cartesian_braking=self.stopped, joint_velocity=[0.]*7,
                      F_T_EE=np.eye(4).flatten(order="F").tolist(),
                      gripper_feedback=dict(version="gripper_feedback_v1", available=True, valid=True,
                          fresh=True, is_grasped=False, command_pending=False, close_latched=False,
                          fault_latched=False, device_time_ms=int(self.clock.time()*1000),
                          state_ts=self.clock.time(), age_sec=0.))
        if self.active:
            active = self.active
            elapsed = self.clock.time()-active["adopted"]
            if not self.stopped:
                active["rows"] = min(CHUNK, int(elapsed/DT))
            if active["rows"] == CHUNK and active["id"] not in self.completed:
                self.completed.append(active["id"])
            status.update(action_id=active["id"], total_rows=CHUNK, first_row=0,
                          completed_rows=active["rows"])
            c.update(adoption_ts_unix=active["adopted"], phase_sec=elapsed, adoption_elapsed_sec=elapsed,
                     chunk_completion="horizon_consumed" if active["rows"] == CHUNK else "running",
                     completion_ts_unix=active["adopted"]+CHUNK*DT if active["rows"] == CHUNK else 0.)
        return status


def simulate(monkeypatch, tmp_path, *, result="success", partial_rows=None, display=True,
             inference_delay_sec=0., terminate_during_inference=False):
    project = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(project/"packages/openpi-client/src"))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    rollout = importlib.import_module("examples.fr3_rlt_chunk.chunk_rollout")
    clock, seen_requests, resources = Clock(), [], []
    controller = Controller(clock)
    monkeypatch.setattr(rollout.time, "time", clock.time)
    monkeypatch.setattr(rollout.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(rollout.time, "sleep", clock.sleep)
    monkeypatch.setattr(rollout, "ROOT", tmp_path)
    monkeypatch.setattr(rollout, "source_fingerprint", lambda _: {"id":"frozen-base"})
    monkeypatch.setattr(rollout, "load_cartesian_contract", lambda _: {
        "xyz_min_m":[.2,-.2,0.], "xyz_max_m":[.8,.4,.6]})
    monkeypatch.setattr(rollout, "validate_camera_pair", lambda a,b: None)

    class Resource:
        def __init__(self, *args):
            self.closed = False
            resources.append(self)
        def close(self): self.closed = True

    class Subscriber(Resource):
        def latest(self):
            return SimpleNamespace(capture_ts=clock.time(), execution_status=controller.status(),
                joint_position=np.zeros(7), gripper_position_normalized=.1, gripper_width=.072,
                eef_pos=np.array([.5,.15,.2]), eef_quat_xyzw=np.array([0.,0.,0.,1.]))

    class Camera(Resource):
        def __init__(self, device):
            super().__init__()
            self.value = 11 if device == "front" else 29
        def latest_with_timestamp(self):
            return np.full((20,30,3), self.value, np.uint8), clock.monotonic()

    class FakeSender(Resource):
        def send(self, packet): controller.send(packet)

    class Worker:
        def __init__(self, args, workspace, identity):
            self.metadata = {**identity, "initialization_model":"pi05_base", "action_horizon":50,
                             "rlt_features_ready":True}
            self.error, self.stop, self.results = None, threading.Event(), queue.Queue()
            self.requests = self
            self.waiting = []
            clock.callbacks.append(self.publish)
        def put_nowait(self, req):
            seen_requests.append(req)
            self.waiting.append((clock.time()+inference_delay_sec, req))
            self.publish()
        def publish(self):
            while self.waiting and self.waiting[0][0] <= clock.time():
                _, req = self.waiting.pop(0)
                self.result(req)
        def result(self, req):
            ref = np.tile(np.array([.5+.001*req["request_id"],.15,.2,0,0,0,1,.2],np.float32),(50,1))
            self.results.put(dict(request=req, ref=ref, z_rl=np.full(2048,req["request_id"],np.float32),
                actions=ref[:10].copy(), source="BASE", actor_version=0, actor_ready=False, infer_ms=0.))

    class Gamepad(Resource):
        def __init__(self, *args):
            super().__init__(); self.first, self.started, self.labelled = True, False, False
        def latest(self):
            if self.first:
                self.first = False
                return SimpleNamespace(buttons=frozenset())
            if not self.started and controller.epoch > 0 and controller.owner == "hold":
                self.started = True
                return SimpleNamespace(buttons=frozenset({"start"}))
            ready = len(controller.completed) >= 2
            if terminate_during_inference:
                ready = ready and len(seen_requests) == 3
            if partial_rows is not None:
                ready = ready and controller.active["id"] not in controller.completed and controller.active["rows"] >= partial_rows
            if self.started and not self.labelled and ready:
                self.labelled = True
                button = {"success":"y", "failure":"x", "pause":"back"}[result]
                return SimpleNamespace(buttons=frozenset({button}))
            return SimpleNamespace(buttons=frozenset())

    class Keys:
        def drain(self):
            return {"q"} if list((tmp_path/"run_log/episodes").glob("episode_*.jsonl")) else set()

    class Preview(Resource):
        def poll(self, front, wrist, title):
            assert front.latest_with_timestamp()[0][0,0,0] == 11
            assert wrist.latest_with_timestamp()[0][0,0,0] == 29
            return set()

    class Local(Resource):
        def pending(self): return []
        def update(self, **fields): pass

    for name, fake in {"RobotStateSubscriber":Subscriber,"ZedStream":Camera,"Sender":FakeSender,
            "PolicyWorker":Worker,"Keyboard":Keys,"Xbox":Gamepad,"CameraPreview":Preview,"LocalControlServer":Local}.items():
        monkeypatch.setattr(rollout, name, fake)
    dataset = tmp_path/"dataset"; dataset.mkdir()
    contract = tmp_path/"contract.json"
    identity = {"rlt_source_id":"frozen-base", "rlt_token_id":"frozen-token"}
    contract.write_text(json.dumps(identity))
    args = rollout.parser().parse_args(["--dataset",str(dataset),"--contract",str(contract),
        "--run-dir",str(tmp_path/"run_log"),"--front-camera","front","--wrist-camera","wrist",
        "--display" if display else "--no-display"])
    rollout.run(args)
    assert resources and all(r.closed for r in resources)
    paths = finalized_episode_paths(tmp_path/"run_log")
    assert len(paths) == 1 and not list((tmp_path/"run_log").rglob("*.pending"))
    events = read_episode(paths[0])
    transitions, report = build_transitions(events, expected_contract=identity)
    return SimpleNamespace(events=events, transitions=transitions, report=report,
        requests=seen_requests, controller=controller, run_dir=tmp_path/"run_log")


def test_start_two_real_chunks_fresh_terminal_anchor_and_replay(monkeypatch, tmp_path):
    sim = simulate(monkeypatch, tmp_path)
    assert len(sim.transitions) == 2, sim.report
    assert sim.report["crossed_decision_links"] == 1
    assert not sim.report["errors"]
    assert [t["valid_steps"] for t in sim.transitions] == [10, 10]
    assert [t["done"] for t in sim.transitions] == [False, True]
    np.testing.assert_array_equal(stack_batch(sim.transitions)["valid_steps_mask"], np.ones((2,10)))
    np.testing.assert_array_equal(sim.transitions[-1]["rewards"], [0]*9+[1])
    np.testing.assert_array_equal(sim.transitions[0]["next_z_rl"], sim.transitions[1]["z_rl"])
    assert not np.array_equal(sim.transitions[0]["z_rl"], sim.transitions[0]["next_z_rl"])
    assert [req["purpose"] for req in sim.requests] == ["motion", "motion", "terminal"]
    assert sim.requests[1]["capture_ts"] >= sim.transitions[0]["complete_ts"]
    assert sim.requests[-1]["stop_confirmed"]
    assert sim.events[-1]["event"] == "episode_end" and sim.events[-1]["stop_confirmed"]
    observations = list((sim.run_dir/"observations").glob("*.npz"))
    assert len(observations) == 3
    with np.load(sorted(observations)[0]) as obs:
        assert obs["front"].shape == (224,224,3) and obs["wrist"].shape == (224,224,3)
        assert obs["front"].max() == 11 and obs["wrist"].max() == 29
        assert np.isclose(obs["joints"][6], -np.pi/4)


def test_terminal_partial_has_actual_prefix_mask_and_no_tail_credit(monkeypatch, tmp_path):
    sim = simulate(monkeypatch, tmp_path, partial_rows=4, display=False)
    assert len(sim.transitions) == 3, sim.report
    last = sim.transitions[-1]
    assert last["done"] and last["terminal_partial"] and last["valid_steps"] == 4
    np.testing.assert_array_equal(last["valid_steps_mask"], [1,1,1,1,0,0,0,0,0,0])
    np.testing.assert_array_equal(last["rewards"], [0,0,0,1,0,0,0,0,0,0])
    assert sim.report["accepted_terminal_partial_chunks"] == 1
    assert sim.report["terminal_reward_attached"] and not sim.report["errors"]
    assert len([p for p in sim.controller.packets if p["kind"] == "policy"]) == 3


def test_result_requested_during_old_inference_waits_for_fresh_terminal_anchor(monkeypatch, tmp_path):
    sim = simulate(monkeypatch, tmp_path, inference_delay_sec=.08, terminate_during_inference=True)
    assert len(sim.transitions) == 2 and not sim.report["errors"]
    assert sim.transitions[-1]["done"] and sim.transitions[-1]["rewards"][-1] == 1
    assert [req["purpose"] for req in sim.requests] == ["motion","motion","motion","terminal"]
    discarded = [ev for ev in sim.events if ev["event"] == "inference_discarded"]
    assert len(discarded) == 1 and discarded[0]["request_id"] == 3
    assert discarded[0]["reason"] == "ownership_changed"
    assert [ev["anchor_id"] for ev in sim.events if ev["event"] == "anchor"] == ["anchor_1","anchor_2","anchor_4"]
    assert len([p for p in sim.controller.packets if p["kind"] == "policy"]) == 2


@pytest.mark.parametrize("result,done", [("failure",True),("pause",False)])
def test_failure_and_pause_are_distinct_from_success(monkeypatch, tmp_path, result, done):
    sim = simulate(monkeypatch, tmp_path, result=result)
    assert len(sim.transitions) == 2, sim.report
    assert sim.transitions[-1]["done"] is done
    assert sim.transitions[-1]["truncated"] is (not done)
    assert not np.stack([t["rewards"] for t in sim.transitions]).any()
    assert sim.report["positive_rewards"] == 0
