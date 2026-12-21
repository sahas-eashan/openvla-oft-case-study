"""Publish current simulator images to the RAM-only live viewer.

Imported by live_inference.py.  Each status update (and, at most every 0.2 s,
a JPEG of the third-person + wrist camera) is POSTed to live_server.py on
127.0.0.1:18889, authenticated with the token in ``.runtime/live.token``.
The viewer must be running while live_inference.py runs, otherwise ``send``
raises a connection error.
"""
import base64
import io
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


class LiveClient:
    def __init__(self, root=None):
        root = root or Path(__file__).resolve().parents[1]
        self.token = (root / ".runtime/live.token").read_text().strip()
        self.last_frame = 0.0

    def send(self, status, observation=None, force=False):
        payload = dict(status)
        # Throttle frames to ~5 fps; status-only updates are always sent.
        if observation is not None and (force or time.monotonic() - self.last_frame >= 0.2):
            import numpy as np
            from PIL import Image
            # LIBERO renders images upside down; [::-1, ::-1] rotates them by 180 degrees.
            views = np.concatenate([observation["agentview_image"][::-1, ::-1],
                                    observation["robot0_eye_in_hand_image"][::-1, ::-1]], axis=1)
            with io.BytesIO() as buffer:
                Image.fromarray(views).save(buffer, format="JPEG", quality=85)
                payload["jpeg"] = base64.b64encode(buffer.getvalue()).decode()
            self.last_frame = time.monotonic()
        request = Request("http://127.0.0.1:18889/update", data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"})
        with urlopen(request, timeout=3) as response:
            response.read()
