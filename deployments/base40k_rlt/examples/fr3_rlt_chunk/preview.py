"""Live front/wrist RGB preview, independent of policy request cadence."""
from __future__ import annotations

import time

import cv2
import numpy as np


class CameraPreview:
    title = "FR3 BASE40K C10 RLT - FRONT | WRIST"

    def __init__(self):
        # The caller constructs this before claiming robot ownership so GUI
        # initialization cannot consume the 250ms command lease.
        self.last_render = -float("inf")
        self.closed = False
        cv2.namedWindow(self.title,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title,1280,440)

    @staticmethod
    def panel(front,wrist,mode):
        result = np.zeros((440,1280,3),np.uint8)
        now = time.monotonic()
        for index,(name,(rgb,stamp)) in enumerate((("FRONT",front),("WRIST",wrist))):
            offset = index*640
            if rgb is not None:
                # Resize/color conversion only touch preview buffers. Inputs
                # used for inference/recording keep their original pixels.
                view = cv2.cvtColor(cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR)
                result[35:395,offset:offset+640] = view
            age = "missing" if stamp is None else f"{max(0.,now-stamp)*1000:.0f} ms"
            cv2.putText(result,f"{name}  receive age: {age}",(offset+12,24),
                        cv2.FONT_HERSHEY_SIMPLEX,.6,(80,230,120),1,cv2.LINE_AA)
        cv2.putText(result,f"{mode} | START/o: auto LB/c: gate Y/s: success X/f: fail B/r: reset p: pause q: exit",
                    (12,425),cv2.FONT_HERSHEY_SIMPLEX,.49,(220,220,220),1,cv2.LINE_AA)
        return result

    def poll(self,front,wrist,mode):
        if self.closed:
            return {"q"}
        now = time.monotonic()
        if now-self.last_render>=1/30:
            cv2.imshow(self.title,self.panel(front.latest_with_timestamp(),wrist.latest_with_timestamp(),mode))
            self.last_render=now
        key=cv2.waitKey(1)&0xff
        if cv2.getWindowProperty(self.title,cv2.WND_PROP_VISIBLE)<1:
            return {"q"}
        if key in (27,ord("q")):
            return {"q"}
        return {chr(key).lower()} if key in [ord(c) for c in "omcsfpr"] else set()

    def close(self):
        if not self.closed:
            cv2.destroyWindow(self.title)
            self.closed=True
