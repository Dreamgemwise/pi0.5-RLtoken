"""Xbox input mapping adapted from the user's tested evdev takeover layer.

No differential IK, old FR3 environment, old camera mapping or action transport
is imported. A fresh kernel ioctl is performed on each poll; this detects reader
and device errors, but does not prove radio delivery on every wireless adapter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time

import numpy as np


@dataclass(frozen=True)
class Snapshot:
    axes: dict = field(default_factory=dict)
    buttons: frozenset = frozenset()
    receipt_monotonic: float = 0.
    error: str = ""


class Xbox:
    def __init__(self, device=None):
        from evdev import InputDevice, ecodes as e, list_devices
        self.e = e
        self.axes = {"left_x":e.ABS_X,"left_y":e.ABS_Y,"right_x":e.ABS_RX,
                     "right_y":e.ABS_RY,"lt":e.ABS_Z,"rt":e.ABS_RZ,
                     "dpad_x":e.ABS_HAT0X,"dpad_y":e.ABS_HAT0Y}
        def face(modern,legacy):
            return getattr(e,modern,getattr(e,legacy))
        self.keys = {"a":face("BTN_SOUTH","BTN_A"),"b":face("BTN_EAST","BTN_B"),
                     "x":face("BTN_NORTH","BTN_X"),"y":face("BTN_WEST","BTN_Y"),
                     "lb":e.BTN_TL,"rb":e.BTN_TR,"back":e.BTN_SELECT,"start":e.BTN_START}
        self.device = None
        for path in [device] if device else list_devices():
            candidate = InputDevice(path)
            caps = candidate.capabilities()
            codes = {i[0] if isinstance(i, tuple) else i for i in caps.get(e.EV_ABS, [])}
            if e.ABS_X in codes and e.BTN_TR in caps.get(e.EV_KEY, []):
                self.device = candidate
                break
            candidate.close()
        if self.device is None:
            raise RuntimeError("No Xbox evdev device with sticks and RB; check /dev/input/by-id permissions")
        self.name = f"{self.device.name} ({self.device.path})"
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.state = Snapshot()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="rlt-xbox-input")
        self.thread.start()

    def _loop(self):
        try:
            while not self.stop.is_set():
                begin = time.monotonic()
                # Drain pending events, resample ioctl state so SYN_DROPPED cannot
                # leave a stale pressed RB snapshot in userspace.
                try:
                    for _ in self.device.read():
                        pass
                except BlockingIOError:
                    pass
                active = set(self.device.active_keys())
                axes = {}
                for name, code in self.axes.items():
                    info = self.device.absinfo(code)
                    if info is None:
                        raise RuntimeError(f"Required Xbox axis absent: {name}")
                    if name in {"lt", "rt"}:
                        value = (info.value-info.min)/max(1,info.max-info.min)
                    else:
                        value = (info.value-(info.max+info.min)/2)/max(1,(info.max-info.min)/2)
                    axes[name] = float(np.clip(value, -1., 1.))
                state = Snapshot(axes, frozenset(k for k,v in self.keys.items() if v in active), time.monotonic())
                with self.lock:
                    self.state = state
                self.stop.wait(max(0., 1/120-(time.monotonic()-begin)))
        except Exception as error:
            with self.lock:
                self.state = Snapshot(error=str(error))

    def latest(self):
        with self.lock:
            state = self.state
        if state.error:
            raise RuntimeError(f"Xbox reader failed: {state.error}")
        if time.monotonic()-state.receipt_monotonic > .15:
            raise RuntimeError("Xbox input reader is stale")
        return state

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1.)
        self.device.close()


class AxisFilter:
    def __init__(self, deadzone=.08, alpha=.20):
        self.deadzone, self.alpha = deadzone, alpha
        self.filtered = np.zeros(6)

    def reset(self):
        self.filtered[:] = 0.

    def twist(self, axes, dt, linear_speed=.03, angular_speed=.20):
        def axis(name):
            value = axes.get(name,0.)
            return np.sign(value)*max(0.,(abs(value)-self.deadzone)/(1-self.deadzone))
        # Same base-frame directions as the user's earlier takeover mapping.
        target = np.array([-axis("dpad_y"),-axis("dpad_x"),-axis("right_y"),
                           -axis("left_x"),-axis("left_y"),-axis("right_x")])
        alpha = 1-(1-self.alpha)**(max(0.,dt)*15)
        desired = (1-alpha)*self.filtered+alpha*target
        self.filtered += np.clip(desired-self.filtered,-2*dt,2*dt)
        # Preserve the tested direct D-pad behavior; OTG still bounds execution.
        self.filtered[:2] = target[:2]
        for section, speed in [(slice(0,3),linear_speed),(slice(3,6),angular_speed)]:
            norm = np.linalg.norm(self.filtered[section])
            target[section] = self.filtered[section]*speed/max(1.,norm)
        return target
