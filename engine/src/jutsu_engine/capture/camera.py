"""Threaded webcam capture that always hands out the NEWEST frame.

A background thread reads the camera as fast as it can. `read()` returns the latest
frame and drops older ones, so slow processing never builds up a delay (lag).
"""

from __future__ import annotations

import glob
import re
import sys
import threading
import time

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or stops delivering frames."""


def list_cameras() -> list[int]:
    """Return camera indices. On Linux this reads /dev/video*; elsewhere it probes 0-4."""
    if sys.platform.startswith("linux"):
        indices = []
        for path in glob.glob("/dev/video*"):
            match = re.fullmatch(r"/dev/video(\d+)", path)
            if match:
                indices.append(int(match.group(1)))
        return sorted(indices)
    found = []
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            found.append(i)
        cap.release()
    return found


class Camera:
    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._last_read_id = 0
        self._error: str | None = None

    # ---- lifecycle -----------------------------------------------------
    def start(self) -> "Camera":
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Cannot open camera index {self.index}. Cameras found: {list_cameras() or 'none'}. "
                "Close other apps using the camera, check the index, and on Linux make sure your "
                "user is in the 'video' group."
            )
        # MJPG gives 30 FPS at 640x480 on most USB webcams; the default format is often slower.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap = cap
        self._stop.clear()
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="camera-capture", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # ---- capture thread --------------------------------------------------
    def _loop(self) -> None:
        assert self._cap is not None
        failures = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > 50:
                    self._error = "Camera stopped delivering frames (unplugged or in use?)."
                    return
                time.sleep(0.01)
                continue
            failures = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    @property
    def frames_read(self) -> int:
        """Number of the frame `read()` returned last, counting skipped ones."""
        return self._last_read_id

    # ---- reading ---------------------------------------------------------
    @property
    def actual_size(self) -> tuple[int, int]:
        """(width, height) the camera really delivers; it may differ from what was requested."""
        if self._cap is None:
            return (self.width, self.height)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def read(self, timeout: float = 2.0) -> np.ndarray:
        """Block until a NEW frame is available and return a copy of it."""
        deadline = time.monotonic() + timeout
        while True:
            if self._error:
                raise CameraError(self._error)
            with self._lock:
                if self._frame is not None and self._frame_id != self._last_read_id:
                    self._last_read_id = self._frame_id
                    return self._frame.copy()
            if time.monotonic() > deadline:
                raise CameraError("Timed out waiting for a camera frame.")
            time.sleep(0.002)


class BrowserCamera(Camera):
    """Frames come from a web page on another device, not from a camera on this computer."""

    def start(self) -> "BrowserCamera":
        return self

    def read(self, timeout: float = 4.0) -> np.ndarray:
        return super().read(timeout)  # Wi-Fi can pause for longer than a cable

    def feed(self, jpeg: bytes) -> None:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
        if frame is None:
            self._error = "The page sent a camera frame that is not an image."
            return
        if self.mirror:
            frame = cv2.flip(frame, 1)
        with self._lock:
            self._frame = frame
            self._frame_id += 1
