"""
Low-latency PID steering & dynamic speed controller.

Maps lane tracking error + lookahead curvature into:
- wheel: 0%..100% (50% = straight, 55% = slightly right, 45% = slightly left)
- speed: 0%..100% (faster on straights, slower on tight corners; no reverse)
"""

from __future__ import annotations

import numpy as np

from controller.lane_detector import LaneDetectionResult
from shared.interfaces import ControlCommand


class PIDSpeedController:
    """Zero-human-in-the-loop autonomous steering & throttle controller."""

    def __init__(
        self,
        kp: float = 44.0,
        k_heading: float = 34.0,
        ki: float = 0.2,
        kd: float = 1.5,
        min_speed: float = 48.0,
        max_speed: float = 95.0,
        steering_smooth: float = 0.28,
    ) -> None:
        self.kp = kp
        self.k_heading = k_heading
        self.ki = ki
        self.kd = kd
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.steering_smooth = steering_smooth

        self._integral = 0.0
        self._prev_error: float | None = None
        self._filt_deriv = 0.0
        self._prev_wheel = 50.0
        self._prev_speed = min_speed

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = None
        self._filt_deriv = 0.0
        self._prev_wheel = 50.0
        self._prev_speed = self.min_speed

    def compute(self, lane: LaneDetectionResult, dt: float = 0.04) -> ControlCommand:
        dt = max(1e-3, float(dt))

        # Stanley-inspired visual servoing:
        # 1) Lateral offset error at mid-lookahead keeps the car centered in the lane
        # 2) Heading error (far - near) aligns the car with the road tangent in tight hairpins
        lateral_err = 0.5 * (lane.near_error + lane.far_error)
        heading_err = lane.far_error - lane.near_error

        # PID on lateral error + feedforward heading alignment
        self._integral = float(np.clip(self._integral + lateral_err * dt, -0.35, 0.35))
        if self._prev_error is None:
            raw_deriv = 0.0
        else:
            raw_deriv = (lateral_err - self._prev_error) / dt
        self._prev_error = lateral_err
        self._filt_deriv = 0.75 * self._filt_deriv + 0.25 * raw_deriv

        raw_wheel = 50.0 + (
            self.kp * lateral_err
            + self.k_heading * heading_err
            + self.ki * self._integral
            + self.kd * self._filt_deriv
        )
        raw_wheel = float(np.clip(raw_wheel, 0.0, 100.0))

        # Exponential smoothing prevents servo jitter
        wheel = self.steering_smooth * self._prev_wheel + (1.0 - self.steering_smooth) * raw_wheel
        self._prev_wheel = wheel

        # Dynamic speed scheduling: full speed on straights, brake smoothly for curves
        steer_effort = abs(wheel - 50.0) / 50.0          # 0.0 .. 1.0
        turn_severity = min(1.0, 0.90 * steer_effort + 0.85 * abs(heading_err))
        target_speed = self.max_speed - (self.max_speed - self.min_speed) * turn_severity

        # Safety slow-down if lane detection confidence drops
        if lane.confidence < 0.25:
            target_speed = min(target_speed, self.min_speed)

        # Smooth throttle transitions
        speed = 0.5 * self._prev_speed + 0.5 * target_speed
        speed = float(np.clip(speed, 0.0, 100.0))
        self._prev_speed = speed

        return ControlCommand(wheel=wheel, speed=speed).clamped()
