"""
Standalone Control Unit.

Plugs into ANY `CarBackend` (Simulator, Recorded Video, or Real RC Car)
without knowing or importing anything about the backend's internals.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2

from controller.lane_detector import LaneDetector
from controller.overlay import draw_overlay
from controller.pid_controller import PIDSpeedController
from shared.interfaces import CarBackend, ControlCommand, Telemetry
from shared.logger import RunLogger


@dataclass
class RunSummary:
    frames: int
    duration_s: float
    avg_fps: float
    laps: int
    best_lap_s: Optional[float]
    out_of_lane_count: int
    log_dir: Optional[str]


class ControlUnit:
    """End-to-end autonomous perception -> control -> overlay -> logging loop."""

    def __init__(
        self,
        detector: Optional[LaneDetector] = None,
        controller: Optional[PIDSpeedController] = None,
    ) -> None:
        self.detector = detector or LaneDetector()
        self.controller = controller or PIDSpeedController()

    def process_frame(
        self,
        raw_frame,
        dt: float,
        telemetry: Optional[Telemetry] = None,
    ) -> tuple[ControlCommand, any]:
        """Run perception + PID + overlay on a single raw BGR frame."""
        lane = self.detector.detect(raw_frame)
        cmd = self.controller.compute(lane, dt=dt)
        overlay = draw_overlay(raw_frame, lane, cmd, telemetry=telemetry)
        return cmd, overlay

    def run(
        self,
        backend: CarBackend,
        duration_s: float = 60.0,
        display: bool = True,
        record: bool = True,
        run_name: str = "race",
        window_title: str = "Ex4 Autonomous Control Unit",
    ) -> RunSummary:
        """
        Execute a full autonomous run on `backend` for up to `duration_s` seconds
        (or until video EOF / user presses Q).
        """
        self.controller.reset()
        raw_frame, telemetry = backend.reset()
        dt = 1.0 / max(1.0, backend.fps)

        logger = RunLogger(
            base_dir="logs",
            run_name=run_name,
            fps=backend.fps,
            frame_size=backend.frame_size,
            enabled=record,
        )

        frames_done = 0
        t_wall_start = time.perf_counter()

        try:
            while raw_frame is not None:
                if duration_s > 0 and telemetry.timestamp >= duration_s:
                    break

                cmd, overlay = self.process_frame(raw_frame, dt=dt, telemetry=telemetry)
                logger.log(
                    frame_index=telemetry.frame_index,
                    raw_frame=raw_frame,
                    overlay_frame=overlay,
                    cmd=cmd,
                    timestamp=telemetry.timestamp,
                )
                frames_done += 1

                if display:
                    cv2.imshow(window_title, overlay)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

                raw_frame, telemetry = backend.step(cmd)
        finally:
            logger.close()
            if display:
                cv2.destroyAllWindows()

        wall_elapsed = max(1e-6, time.perf_counter() - t_wall_start)
        return RunSummary(
            frames=frames_done,
            duration_s=telemetry.timestamp,
            avg_fps=frames_done / wall_elapsed,
            laps=telemetry.lap_count,
            best_lap_s=telemetry.best_lap_time,
            out_of_lane_count=telemetry.out_of_lane_count,
            log_dir=logger.run_dir if record else None,
        )
