"""Demand-driven decoding on a dedicated thread, with a replaceable seek request."""
from __future__ import annotations

import threading

import cv2
import numpy as np
from PySide6 import QtCore, QtGui

from .data import Camera
from .sync import Alignment


def frame_index(times: np.ndarray, time_s: float) -> int | None:
    if not len(times) or time_s < times[0]:
        return None
    interval = float(np.median(np.diff(times[-100:]))) if len(times) > 1 else 0.
    if time_s > times[-1] + interval:
        return None
    return min(len(times) - 1, max(0, int(np.searchsorted(times, time_s, side="right")) - 1))


class VideoDecoder(QtCore.QThread):
    frames = QtCore.Signal(int, object)
    diagnostic = QtCore.Signal(str)

    def __init__(self, cameras: list[Camera], alignment: Alignment, parent=None):
        super().__init__(parent)
        self.cameras = cameras
        self.alignment = alignment
        self._condition = threading.Condition()
        self._request = None
        self._stop = False

    def request(self, token: int, ws_time: float):
        with self._condition:
            self._request = (token, float(self.alignment.to_session(ws_time)))
            self._condition.notify()

    def stop(self):
        with self._condition:
            self._stop = True
            self._condition.notify()

    def run(self):
        captures = {}
        indexes = {}
        cached = {}
        counts = {}
        try:
            for camera in self.cameras:
                if self._stop:
                    return
                capture = cv2.VideoCapture(str(camera.path))
                captures[camera.channel] = capture
                indexes[camera.channel] = -1
                counts[camera.channel] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if not capture.isOpened():
                    self.diagnostic.emit(f"Camera {camera.channel}: unable to decode {camera.path.name}.")
                elif counts[camera.channel] != len(camera.host_times):
                    self.diagnostic.emit(f"Camera {camera.channel}: Video has {counts[camera.channel]:,} frames and log has {len(camera.host_times):,} timestamps; only their common range is available.")
            while True:
                with self._condition:
                    while self._request is None and not self._stop:
                        self._condition.wait()
                    if self._stop:
                        return
                    token, time_s = self._request
                    self._request = None
                results = []
                for camera in self.cameras:
                    if self._stop:
                        return
                    channel = camera.channel
                    capture = captures[channel]
                    index = frame_index(camera.host_times, time_s)
                    if index is None:
                        results.append((channel, -1, None, "Outside video time range"))
                        continue
                    if not capture.isOpened() or index >= counts[channel]:
                        results.append((channel, index, None, "Video frame unavailable"))
                        continue
                    if index == indexes[channel] and channel in cached:
                        results.append((channel, index, cached[channel], ""))
                        continue
                    next_index = indexes[channel] + 1
                    if 0 <= index - next_index <= 60:
                        for _ in range(index - next_index):
                            if self._stop:
                                return
                            capture.grab()
                    else:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = capture.read()
                    if not ok:
                        indexes[channel] = -1000
                        results.append((channel, index, None, "Video decoding failed"))
                        continue
                    indexes[channel] = index
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QtGui.QImage.Format.Format_RGB888).copy()
                    cached[channel] = image
                    results.append((channel, index, image, ""))
                self.frames.emit(token, results)
        except Exception as exc:
            self.diagnostic.emit(f"Video decoder: {exc}")
        finally:
            for capture in captures.values():
                capture.release()
