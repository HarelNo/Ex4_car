"""
Decoupled communication contract between any Vehicle Backend
(Simulator, Real RC Car, or Recorded Video Replay) and the Control Unit.

Rules:
- Steering (`wheel`): 0.0 to 100.0 (0 = full left, 50 = straight, 100 = full right; e.g., 55 = slightly right)
- Throttle (`speed`): 0.0 to 100.0 (0 = stop, 100 = full forward; no reverse needed)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class ControlCommand:
    """Normalized vehicle command sent from the Control Unit to a Backend."""

    wheel: float = 50.0  # 0.0 (full left) .. 50.0 (straight) .. 100.0 (full right)
    speed: float = 0.0   # 0.0 (stop) .. 100.0 (full forward)

    def clamped(self) -> "ControlCommand":
        return ControlCommand(
            wheel=float(np.clip(self.wheel, 0.0, 100.0)),
            speed=float(np.clip(self.speed, 0.0, 100.0)),
        )


@dataclass
class Telemetry:
    """Backend status returned alongside each FPV frame."""

    timestamp: float = 0.0
    frame_index: int = 0
    out_of_lane: bool = False
    out_of_lane_count: int = 0
    lap_count: int = 0
    lap_progress: float = 0.0        # 0.0 .. 1.0 around the track
    last_lap_time: Optional[float] = None
    best_lap_time: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class CarBackend(ABC):
    """
    Abstract interface that decouples the Control Unit from the vehicle source.

    Swap `SimulatorBackend` for `RealCarBackend` or `VideoFileBackend`
    without changing a single line of Control Unit code.
    """

    @property
    @abstractmethod
    def fps(self) -> float:
        """Nominal camera frame rate in frames per second."""

    @property
    @abstractmethod
    def frame_size(self) -> tuple[int, int]:
        """Frame dimensions as (width, height)."""

    @abstractmethod
    def reset(self) -> tuple[np.ndarray, Telemetry]:
        """Reset backend to starting state and return the initial (frame, telemetry)."""

    @abstractmethod
    def get_frame(self) -> tuple[Optional[np.ndarray], Telemetry]:
        """Fetch the latest raw BGR FPV frame and telemetry. Returns (None, telemetry) at EOF."""

    @abstractmethod
    def send_command(self, cmd: ControlCommand) -> None:
        """Apply a steering/throttle command to the vehicle."""

    def step(self, cmd: ControlCommand) -> tuple[Optional[np.ndarray], Telemetry]:
        """Convenience helper: send command, then fetch the resulting frame."""
        self.send_command(cmd.clamped())
        return self.get_frame()

    def close(self) -> None:
        """Release any hardware, sockets, or video handles."""
        return None
