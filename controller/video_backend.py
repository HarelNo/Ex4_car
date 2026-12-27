"""
Recorded-video backend adapter implementing `shared.interfaces.CarBackend`.

Lets the exact same `ControlUnit` run on any real `.mp4` FPV recording
to verify lane detection, yellow middle-line overlay, Wheel/Speed commands,
and CSV/video logging before live racing.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from shared.interfaces import CarBackend, ControlCommand, Telemetry


class VideoFileBackend(CarBackend):
    """Streams frames from an `.mp4` FPV recording through the `CarBackend` interface."""

    def __init__(self, video_path: str, max_width: Optional[int] = None) -> None:
        self.video_path = video_path
        self.max_width = max_width
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {video_path}")

        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 25.0
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if max_width is not None and w > max_width:
            h = int(round(h * max_width / w))
            w = int(max_width)
        self._size = (w, h)
        self._frame_index = 0
        self._last_cmd = ControlCommand()

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    def reset(self) -> tuple[np.ndarray, Telemetry]:
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._frame_index = 0
        frame, tel = self.get_frame()
        if frame is None:
            raise RuntimeError(f"Video appears empty: {self.video_path}")
        return frame, tel

    def send_command(self, cmd: ControlCommand) -> None:
        # Recorded video is open-loop; store command for reference/logging
        self._last_cmd = cmd.clamped()

    def get_frame(self) -> tuple[Optional[np.ndarray], Telemetry]:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None, Telemetry(
                timestamp=self._frame_index / self._fps,
                frame_index=self._frame_index,
            )

        if (frame.shape[1], frame.shape[0]) != self._size:
            frame = cv2.resize(frame, self._size)

        tel = Telemetry(
            timestamp=self._frame_index / self._fps,
            frame_index=self._frame_index,
        )
        self._frame_index += 1
        return frame, tel

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
