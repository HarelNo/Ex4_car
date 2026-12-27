"""
Behavioral Cloning (Imitation Learning) Pilot (`controller/bc_pilot.py`).

Inspired by DonkeyCar and DeepPiCar Part 5 (End-to-End PilotNet), adapted to
run in pure NumPy (< 0.2 ms/frame on CPU) with zero heavy ML dependencies.

Key design for generalizing from just 1-3 manual laps:
- Input is the color-agnostic 2-sided ridge line mask (`LaneDetector._extract_line_mask`)
  of the lower half of the frame (`y = 48%..96%`), downsampled to `48x24` and lightly
  smoothed. Background clutter, lighting shifts, and mat color vanish completely.
- 2-layer MLP (`1152 -> 64 ReLU -> 1 tanh`) maps the 48x24 road mask directly to
  continuous steering `wheel in [0%, 100%]` (no brittle left/right wall labeling!).
- Trained with horizontal-flip symmetry (guarantees zero left/right bias) and
  horizontal-shift recovery augmentation (teaches the car to steer back to center).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from controller.lane_detector import LaneDetector

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "bc_model.npz")


@dataclass
class BCResult:
    wheel_pct: float
    raw_wheel_pct: float
    input_grid: np.ndarray           # (H_grid, W_grid) float32 in [0, 1]
    line_mask: Optional[np.ndarray] = None


def _trapezoid_mask(grid_h: int, grid_w: int, top_margin_frac: float = 0.22) -> np.ndarray:
    """Binary corridor mask that blanks top-left/top-right outside-road clutter."""
    mask = np.zeros((grid_h, grid_w), dtype=np.float32)
    top_x0 = int(round(grid_w * top_margin_frac))
    top_x1 = grid_w - 1 - top_x0
    poly = np.array(
        [[0, grid_h - 1], [top_x0, 0], [top_x1, 0], [grid_w - 1, grid_h - 1]],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(mask, poly, 1.0)
    return mask


def extract_bc_grid(
    frame_bgr: np.ndarray,
    roi_top_ratio: float = 0.65,
    roi_bottom_ratio: float = 0.96,
    grid_w: int = 48,
    grid_h: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a smoothed, corridor-masked, color-agnostic `(grid_h, grid_w)` road mask in `[0, 1]`."""
    h = frame_bgr.shape[0]
    y_top = int(round(h * roi_top_ratio))
    y_bot = int(round(h * roi_bottom_ratio))
    roi = frame_bgr[y_top:y_bot, :]

    line_mask = LaneDetector._extract_line_mask(roi)
    small = cv2.resize(line_mask, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0.7)
    grid = (small.astype(np.float32) * (1.0 / 255.0)) * _trapezoid_mask(grid_h, grid_w)
    return grid, line_mask


class BehavioralCloningPilot:
    """Pure-NumPy MLP behavioral cloning steering controller."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        ema_alpha: float = 0.75,
    ) -> None:
        self.model_path = model_path
        self.ema_alpha = float(ema_alpha)
        self.prev_wheel: float = 50.0

        self.W1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.W2: Optional[np.ndarray] = None
        self.b2: Optional[np.ndarray] = None
        self.grid_w: int = 48
        self.grid_h: int = 24
        self.roi_top_ratio: float = 0.65
        self.roi_bottom_ratio: float = 0.96

        if os.path.exists(model_path):
            self.load(model_path)

    @property
    def is_loaded(self) -> bool:
        return self.W1 is not None and self.W2 is not None

    def load(self, model_path: str) -> None:
        data = np.load(model_path)
        self.W1 = data["W1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.W2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        self.grid_w = int(data["grid_w"])
        self.grid_h = int(data["grid_h"])
        self.roi_top_ratio = float(data["roi_top_ratio"])
        self.roi_bottom_ratio = float(data["roi_bottom_ratio"])
        self.model_path = model_path

    def reset(self) -> None:
        self.prev_wheel = 50.0

    def predict_grid(self, grid: np.ndarray) -> float:
        """Predict raw steering `wheel_pct in [0, 100]` from a `(grid_h, grid_w)` float32 grid."""
        if not self.is_loaded:
            return 50.0
        x = grid.reshape(1, -1)
        h = np.maximum(0.0, x @ self.W1 + self.b1)
        y = float(np.tanh((h @ self.W2 + self.b2)[0, 0]))
        # Slight contrast boost on turns so corners reach full mechanical lock cleanly
        y = float(np.clip(y * 1.20, -1.0, 1.0))
        return float(np.clip(50.0 + 50.0 * y, 0.0, 100.0))

    def process(self, frame_bgr: np.ndarray, return_mask: bool = False) -> BCResult:
        grid, line_mask = extract_bc_grid(
            frame_bgr,
            roi_top_ratio=self.roi_top_ratio,
            roi_bottom_ratio=self.roi_bottom_ratio,
            grid_w=self.grid_w,
            grid_h=self.grid_h,
        )
        raw_wheel = self.predict_grid(grid)
        wheel = (1.0 - self.ema_alpha) * self.prev_wheel + self.ema_alpha * raw_wheel
        self.prev_wheel = wheel
        return BCResult(
            wheel_pct=float(np.clip(wheel, 0.0, 100.0)),
            raw_wheel_pct=raw_wheel,
            input_grid=grid,
            line_mask=line_mask if return_mask else None,
        )


def draw_bc_overlay(
    frame_bgr: np.ndarray,
    res: BCResult,
    mode_label: str = "MANUAL",
    model_loaded: bool = True,
) -> np.ndarray:
    """Draw Behavioral Cloning steering gauge, arrow, and neural-net input thumbnail."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    status_color = (0, 255, 0) if mode_label == "AUTO" else (0, 255, 255)
    if not model_loaded:
        txt = f"Mode: {mode_label} | BC-PILOT (NO MODEL — run train_bc.py)"
        status_color = (0, 0, 255)
    else:
        txt = f"Mode: {mode_label} | BC-PILOT | Wheel: {res.wheel_pct:3.0f}%"
    cv2.putText(out, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2, cv2.LINE_AA)

    # Steering gauge bar at top-center
    bar_w, bar_h = 240, 20
    x0 = (w - bar_w) // 2
    y0 = 46
    cv2.rectangle(out, (x0, y0), (x0 + bar_w, y0 + bar_h), (25, 25, 30), -1)
    cv2.rectangle(out, (x0, y0), (x0 + bar_w, y0 + bar_h), (180, 180, 180), 1)
    mid_x = x0 + bar_w // 2
    cv2.line(out, (mid_x, y0), (mid_x, y0 + bar_h), (220, 220, 220), 2)

    knob_x = int(round(x0 + (res.wheel_pct / 100.0) * bar_w))
    bar_col = (0, 255, 0) if abs(res.wheel_pct - 50.0) < 12.0 else (0, 200, 255)
    cv2.rectangle(out, (min(mid_x, knob_x), y0 + 2), (max(mid_x, knob_x), y0 + bar_h - 2), bar_col, -1)

    # Steering heading ray from bottom-center
    norm = (res.wheel_pct - 50.0) / 50.0
    start_pt = (w // 2, h - 8)
    end_pt = (int(np.clip(w // 2 + norm * (w * 0.38), 10, w - 10)), int(h * 0.62))
    cv2.arrowedLine(out, start_pt, end_pt, (0, 255, 255), 4, cv2.LINE_AA, tipLength=0.18)

    # Small thumbnail of the exact 48x24 grid fed into the neural net (bottom-right)
    tw, th = 144, 72
    if w >= tw + 20 and h >= th + 20:
        thumb = cv2.resize(
            (np.clip(res.input_grid, 0.0, 1.0) * 255.0).astype(np.uint8),
            (tw, th),
            interpolation=cv2.INTER_NEAREST,
        )
        thumb_bgr = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(thumb_bgr, (0, 0), (tw - 1, th - 1), (0, 255, 255), 1)
        out[h - th - 10 : h - 10, w - tw - 10 : w - 10] = thumb_bgr

    return out
