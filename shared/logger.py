"""
Non-blocking automatic run logger for Simulator, Video, and Real RC Car modes.

Uses a background writer thread so MP4 encoding adds ZERO latency to the
real-time camera display and motor control loop.

For every run, creates `logs/<run_name>_<timestamp>/` containing:
1. raw.mp4      - Original raw FPV video at the exact source frame rate
2. overlay.mp4  - Processed video with overlay
3. commands.csv - Exact per-frame log with columns: time,frame,wheel,speed
"""

from __future__ import annotations

import csv
import os
import queue
import threading
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from shared.interfaces import ControlCommand


class RunLogger:
    """Async background recorder for raw video, overlay video, and CSV commands."""

    def __init__(
        self,
        base_dir: str = "logs",
        run_name: str = "run",
        fps: float = 30.0,
        frame_size: tuple[int, int] = (640, 480),
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.fps = float(fps) if fps > 0 else 30.0
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(base_dir, f"{run_name}_{stamp}")
        self.raw_path = os.path.join(self.run_dir, "raw.mp4")
        self.overlay_path = os.path.join(self.run_dir, "overlay.mp4")
        self.csv_path = os.path.join(self.run_dir, "commands.csv")

        self._raw_writer: Optional[cv2.VideoWriter] = None
        self._overlay_writer: Optional[cv2.VideoWriter] = None
        self._csv_file = None
        self._csv_writer = None
        self._queue: queue.Queue = queue.Queue(maxsize=120)
        self._thread: Optional[threading.Thread] = None

        if self.enabled:
            os.makedirs(self.run_dir, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._raw_writer = cv2.VideoWriter(
                self.raw_path, fourcc, self.fps, self.frame_size
            )
            self._overlay_writer = cv2.VideoWriter(
                self.overlay_path, fourcc, self.fps, self.frame_size
            )
            self._csv_file = open(self.csv_path, mode="w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(["time", "frame", "wheel", "speed"])

            self._thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._thread.start()

    def _writer_loop(self) -> None:
        w, h = self.frame_size
        while True:
            item = self._queue.get()
            if item is None:
                break
            t_sec, frame_index, raw_frame, overlay_frame, wheel, speed = item
            if raw_frame.shape[1] != w or raw_frame.shape[0] != h:
                raw_frame = cv2.resize(raw_frame, (w, h))
            if overlay_frame.shape[1] != w or overlay_frame.shape[0] != h:
                overlay_frame = cv2.resize(overlay_frame, (w, h))

            if self._raw_writer is not None:
                self._raw_writer.write(raw_frame)
            if self._overlay_writer is not None:
                self._overlay_writer.write(overlay_frame)
            if self._csv_writer is not None:
                self._csv_writer.writerow(
                    [f"{t_sec:.4f}", int(frame_index), f"{wheel:.2f}", f"{speed:.2f}"]
                )

    def log(
        self,
        frame_index: int,
        raw_frame: np.ndarray,
        overlay_frame: np.ndarray,
        cmd: ControlCommand,
        timestamp: Optional[float] = None,
    ) -> None:
        """Enqueue one frame for background writing (non-blocking, ~0 ms)."""
        if not self.enabled:
            return
        t_sec = timestamp if timestamp is not None else (frame_index / self.fps)
        try:
            self._queue.put_nowait(
                (t_sec, frame_index, raw_frame.copy(), overlay_frame.copy(), cmd.wheel, cmd.speed)
            )
        except queue.Full:
            # Never stall the real-time control loop if disk temporarily lags
            pass

    def close(self) -> None:
        """Flush pending frames and cleanly close all writers."""
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=5.0)
        if self._raw_writer is not None:
            self._raw_writer.release()
            self._raw_writer = None
        if self._overlay_writer is not None:
            self._overlay_writer.release()
            self._overlay_writer = None
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
