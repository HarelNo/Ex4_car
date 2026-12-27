"""
Kinematic RC car model calibrated directly to `logs/real_car_20261223_121517`:
- Real car speed curve (with motor deadband offset):
    * 0%   ->   0 mm/s (stopped)
    * 10%  -> 122 mm/s (~12.2 cm/s)
    * 20%  -> 170 mm/s (~17.0 cm/s -> ~13.0 s per 2.16 m lap, matching 121517!)
    * 100% -> 550 mm/s (~55.0 cm/s = 1.98 km/h)
- Real car turn rate measured via background optical flow in 121517:
    * ~105 deg/s at 20% speed (full lock), scaling smoothly with speed
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shared.interfaces import ControlCommand


MIN_MOVE_MM_S = 75.0    # motor deadband start speed (just above 0%)
MAX_SPEED_MM_S = 550.0  # 100% throttle (~1.98 km/h); 20% = 170 mm/s (~13 s/lap)


@dataclass
class CarState:
    x_mm: float
    y_mm: float
    heading_rad: float
    velocity_mm_s: float = 0.0
    steering_rad: float = 0.0

    @property
    def speed_kmh(self) -> float:
        return self.velocity_mm_s * 3.6 / 1000.0


class RCPhysics:
    """Mini FPV RC car kinematics calibrated to real_car_20261223_121517."""

    def __init__(
        self,
        min_move_mm_s: float = MIN_MOVE_MM_S,
        max_speed_mm_s: float = MAX_SPEED_MM_S,
        turn_rate_at_20pct_deg_s: float = 105.0,  # measured 93-111 deg/s in 121517!
        accel_tau_s: float = 0.14,
    ) -> None:
        self.min_move_mm_s = float(min_move_mm_s)
        self.max_speed_mm_s = float(max_speed_mm_s)
        self.max_speed_kmh = self.max_speed_mm_s * 3.6 / 1000.0
        self.base_turn_rate_rad_s = math.radians(turn_rate_at_20pct_deg_s)
        self.accel_tau_s = accel_tau_s

    def step(self, state: CarState, cmd: ControlCommand, dt: float) -> CarState:
        """Advance car pose by dt seconds."""
        cmd = cmd.clamped()

        steer_norm = (cmd.wheel - 50.0) / 50.0
        if cmd.speed <= 1.0:
            target_v = 0.0
        else:
            # Matches real car's deadband + linear throttle ramp (20% -> ~170 mm/s)
            target_v = self.min_move_mm_s + (cmd.speed / 100.0) * (self.max_speed_mm_s - self.min_move_mm_s)

        substeps = 4
        sub_dt = dt / substeps
        x, y, yaw, v = (
            state.x_mm,
            state.y_mm,
            state.heading_rad,
            state.velocity_mm_s,
        )

        alpha_v = min(1.0, sub_dt / max(1e-4, self.accel_tau_s))

        for _ in range(substeps):
            v += (target_v - v) * alpha_v
            v = max(0.0, min(self.max_speed_mm_s, v))

            # Turn rate calibrated to ~105 deg/s at 170 mm/s (20% speed), proportional at crawl
            if v > 1.0:
                speed_factor = min(1.4, v / 170.0)
                yaw_rate = steer_norm * self.base_turn_rate_rad_s * speed_factor
            else:
                yaw_rate = 0.0

            x += v * math.cos(yaw) * sub_dt
            y += v * math.sin(yaw) * sub_dt
            yaw += yaw_rate * sub_dt

        yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi
        return CarState(
            x_mm=x,
            y_mm=y,
            heading_rad=yaw,
            velocity_mm_s=v,
            steering_rad=steer_norm * self.base_turn_rate_rad_s,
        )
