"""
Decoupled Simulator Backend implementing `shared.interfaces.CarBackend`.

Zero dependency on `controller/`. Any external controller (Python, socket,
or human keyboard driver) interacts with it purely through:
- `reset()` -> (frame, telemetry)
- `send_command(ControlCommand(wheel, speed))`
- `get_frame()` -> (frame, telemetry)
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from shared.interfaces import CarBackend, ControlCommand, Telemetry
from simulator.calibrate import SimCalibration, load_calibration
from simulator.physics import CarState, RCPhysics
from simulator.renderer import FPVRenderer
from simulator.track import RaceTrack


class SimulatorBackend(CarBackend):
    """Recording-calibrated standalone FPV RC Car Simulator."""

    def __init__(
        self,
        calibration: Optional[SimCalibration] = None,
        render_width: Optional[int] = None,
        fps_override: Optional[float] = None,
        latency_frames: int = 6,
    ) -> None:
        self.cal = calibration or load_calibration()
        if render_width is not None:
            self.cal.render_width = int(render_width)
            self.cal.render_height = int(round(render_width * self.cal.native_height / self.cal.native_width))
        if fps_override is not None:
            self.cal.fps = float(fps_override)

        self.track = RaceTrack(self.cal)
        self.physics = RCPhysics()
        self.renderer = FPVRenderer(self.track, self.cal)

        self._dt = 1.0 / self.cal.fps
        self.latency_frames = max(0, int(latency_frames))
        self._cmd_queue: deque[ControlCommand] = deque()
        self._cmd = ControlCommand(wheel=50.0, speed=0.0)
        self._state = self._make_start_state()
        self._frame_index = 0
        self._sim_time = 0.0

        # Lap & out-of-lane tracking
        self._lap_count = 0
        self._lap_start_time = 0.0
        self._last_lap_time: Optional[float] = None
        self._best_lap_time: Optional[float] = None
        self._prev_progress = 0.0
        self._passed_midpoint = False
        self._was_out_of_lane = False
        self._out_of_lane_count = 0

    def _make_start_state(self) -> CarState:
        sx, sy = self.track.start_xy
        return CarState(
            x_mm=sx,
            y_mm=sy,
            heading_rad=self.track.start_heading,
            velocity_mm_s=0.0,
            steering_rad=0.0,
        )

    @property
    def fps(self) -> float:
        return self.cal.fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return (self.renderer.w, self.renderer.h)

    @property
    def state(self) -> CarState:
        """Read-only access for visualization/debugging tools (never used by controller)."""
        return self._state

    def reset(self) -> tuple[np.ndarray, Telemetry]:
        self._cmd = ControlCommand(wheel=50.0, speed=0.0)
        self._cmd_queue.clear()
        for _ in range(self.latency_frames):
            self._cmd_queue.append(ControlCommand(wheel=50.0, speed=0.0))
        self._state = self._make_start_state()
        self._frame_index = 0
        self._sim_time = 0.0
        self._lap_count = 0
        self._lap_start_time = 0.0
        self._last_lap_time = None
        self._best_lap_time = None
        self._prev_progress = 0.0
        self._passed_midpoint = False
        self._was_out_of_lane = False
        self._out_of_lane_count = 0

        frame = self.renderer.render(self._state)
        return frame, self._build_telemetry()

    def send_command(self, cmd: ControlCommand) -> None:
        clamped = cmd.clamped()
        if self.latency_frames <= 0:
            self._cmd = clamped
        else:
            self._cmd_queue.append(clamped)
            self._cmd = self._cmd_queue.popleft()

    def get_frame(self) -> tuple[Optional[np.ndarray], Telemetry]:
        """Advance physics by one frame (dt = 1/fps) and render the next FPV frame."""
        self._state = self.physics.step(self._state, self._cmd, self._dt)
        self._frame_index += 1
        self._sim_time = self._frame_index * self._dt

        # Keep car inside the physical 1.0m x 0.70m mat bounds
        self._state.x_mm = float(np.clip(self._state.x_mm, 15.0, self.track.width_mm - 15.0))
        self._state.y_mm = float(np.clip(self._state.y_mm, 15.0, self.track.height_mm - 15.0))

        telemetry = self._update_and_build_telemetry()
        frame = self.renderer.render(self._state)
        return frame, telemetry

    def _update_and_build_telemetry(self) -> Telemetry:
        q = self.track.query(self._state.x_mm, self._state.y_mm)

        # Out-of-lane rising-edge counter
        if q.is_out_of_lane and not self._was_out_of_lane:
            self._out_of_lane_count += 1
        self._was_out_of_lane = q.is_out_of_lane

        # Lap completion detection: must pass midpoint (0.4..0.6) then wrap 0.85+ -> <0.15
        if 0.40 <= q.progress <= 0.60:
            self._passed_midpoint = True
        if self._passed_midpoint and self._prev_progress > 0.85 and q.progress < 0.15:
            self._lap_count += 1
            lap_t = self._sim_time - self._lap_start_time
            self._last_lap_time = lap_t
            if self._best_lap_time is None or lap_t < self._best_lap_time:
                self._best_lap_time = lap_t
            self._lap_start_time = self._sim_time
            self._passed_midpoint = False

        self._prev_progress = q.progress
        return self._build_telemetry(q)

    def _build_telemetry(self, q=None) -> Telemetry:
        if q is None:
            q = self.track.query(self._state.x_mm, self._state.y_mm)
        return Telemetry(
            timestamp=self._sim_time,
            frame_index=self._frame_index,
            out_of_lane=q.is_out_of_lane,
            out_of_lane_count=self._out_of_lane_count,
            lap_count=self._lap_count,
            lap_progress=q.progress,
            last_lap_time=self._last_lap_time,
            best_lap_time=self._best_lap_time,
            extra={
                "offset_mm": round(q.signed_offset_mm, 1),
                "velocity_mm_s": round(self._state.velocity_mm_s, 1),
            },
        )
