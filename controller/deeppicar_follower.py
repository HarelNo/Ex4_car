"""
Replication of David Tian's `dctian/DeepPiCar` (`hand_coded_lane_follower.py`)
autonomous lane-following algorithm, adapted with our color-agnostic 2-sided
ridge line extractor so it works on ANY track color (black-on-pink, white-on-dark,
simulator, or classroom mat).

Algorithm (from https://github.com/dctian/DeepPiCar):
1. Extract binary lane-line mask in the bottom ROI (y = 62%..96%)
2. `cv2.HoughLinesP` finds line segments
3. `average_slope_intercept` separates Left (slope < 0) and Right (slope > 0) lines
4. `compute_steering_angle`:
   - 2 lines visible -> aim at midpoint of top endpoints `(left_x2 + right_x2) / 2`
   - 1 line visible  -> follow the slant `(x2 - x1)` of that visible line (handles 90° corners!)
   - `steering_angle = atan(x_offset / y_offset)` in degrees + 90° (90° = straight)
5. `stabilize_steering_angle`:
   - Slew-rate limits steering changes (`±max_dev` per frame) to eliminate zigzagging!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from controller.lane_detector import LaneDetector
from shared.interfaces import ControlCommand


@dataclass
class DeepPiCarResult:
    steering_angle_deg: float                     # 45° (full left) .. 90° (straight) .. 135° (full right)
    wheel_pct: float                              # 0% (full left) .. 50% (straight) .. 100% (full right)
    lane_lines: List[List[int]] = field(default_factory=list)  # [[x1, y1, x2, y2], ...]
    line_mask: Optional[np.ndarray] = None


class DeepPiCarFollower:
    """Drop-in replication of DeepPiCar's HandCodedLaneFollower for our WLtoys 6401/6405 car."""

    def __init__(
        self,
        roi_top_ratio: float = 0.62,
        roi_bottom_ratio: float = 0.96,
        max_angle_dev_two_lines: float = 14.0,
        max_angle_dev_one_line: float = 10.0,
        full_lock_deg: float = 38.0,  # ±38° maps to 0%..100% wheel
    ) -> None:
        self.roi_top_ratio = roi_top_ratio
        self.roi_bottom_ratio = roi_bottom_ratio
        self.max_angle_dev_two_lines = max_angle_dev_two_lines
        self.max_angle_dev_one_line = max_angle_dev_one_line
        self.full_lock_deg = full_lock_deg
        self.curr_steering_angle: float = 90.0

    def reset(self) -> None:
        self.curr_steering_angle = 90.0

    def process(self, frame_bgr: np.ndarray, return_mask: bool = False) -> DeepPiCarResult:
        h, w = frame_bgr.shape[:2]
        y_top = int(round(h * self.roi_top_ratio))
        y_bot = int(round(h * self.roi_bottom_ratio))
        roi = frame_bgr[y_top:y_bot, :]

        # 1. Color-agnostic 2-sided ridge mask (works on black-on-pink & white-on-dark)
        line_mask = LaneDetector._extract_line_mask(roi)

        # 2. HoughLinesP line segment detection (DeepPiCar core)
        segments = cv2.HoughLinesP(
            line_mask,
            rho=1,
            theta=np.pi / 180.0,
            threshold=10,
            minLineLength=10,
            maxLineGap=6,
        )

        # 3. Average slope & intercept into Left (slope < 0) and Right (slope > 0) lines
        lane_lines = self._average_slope_intercept(segments, w, y_top, y_bot)

        # 4. Compute & stabilize steering angle (90° = straight)
        if len(lane_lines) > 0:
            raw_angle = self._compute_steering_angle(w, y_top, y_bot, lane_lines)
            self.curr_steering_angle = self._stabilize_steering_angle(
                self.curr_steering_angle, raw_angle, len(lane_lines)
            )
        # If 0 lines detected, DeepPiCar naturally holds `self.curr_steering_angle`!

        # Map steering angle [90 - full_lock .. 90 + full_lock] -> wheel [0% .. 100%]
        delta = self.curr_steering_angle - 90.0
        wheel_pct = float(np.clip(50.0 + (delta / self.full_lock_deg) * 50.0, 0.0, 100.0))

        return DeepPiCarResult(
            steering_angle_deg=self.curr_steering_angle,
            wheel_pct=wheel_pct,
            lane_lines=lane_lines,
            line_mask=line_mask if return_mask else None,
        )

    def _average_slope_intercept(
        self,
        line_segments: Optional[np.ndarray],
        width: int,
        y_top: int,
        y_bot: int,
    ) -> List[List[int]]:
        if line_segments is None:
            return []

        left_fit: List[Tuple[float, float]] = []
        right_fit: List[Tuple[float, float]] = []

        # DeepPiCar 2/3 region boundaries
        left_boundary = width * (2.0 / 3.0)
        right_boundary = width * (1.0 / 3.0)

        for seg in line_segments:
            x1, y1, x2, y2 = np.asarray(seg).reshape(-1)[:4]
            # Shift y from ROI coordinates back to full-frame coordinates
            y1_f = y1 + y_top
            y2_f = y2 + y_top
            if abs(x2 - x1) < 2:
                continue
            slope = (y2_f - y1_f) / float(x2 - x1)
            # Reject nearly-flat horizontal noise lines
            if abs(slope) < 0.15:
                continue
            intercept = y1_f - slope * x1

            if slope < 0:
                if x1 < left_boundary and x2 < left_boundary:
                    left_fit.append((slope, intercept))
            else:
                if x1 > right_boundary and x2 > right_boundary:
                    right_fit.append((slope, intercept))

        lane_lines: List[List[int]] = []
        if left_fit:
            avg_l = np.median(left_fit, axis=0)
            lane_lines.append(self._make_points(width, y_top, y_bot, avg_l))
        if right_fit:
            avg_r = np.median(right_fit, axis=0)
            lane_lines.append(self._make_points(width, y_top, y_bot, avg_r))
        return lane_lines

    @staticmethod
    def _make_points(width: int, y_top: int, y_bot: int, line_params: np.ndarray) -> List[int]:
        slope, intercept = float(line_params[0]), float(line_params[1])
        x1 = int(np.clip((y_bot - intercept) / slope, -width, 2 * width))
        x2 = int(np.clip((y_top - intercept) / slope, -width, 2 * width))
        return [x1, y_bot, x2, y_top]

    @staticmethod
    def _compute_steering_angle(
        width: int,
        y_top: int,
        y_bot: int,
        lane_lines: List[List[int]],
    ) -> float:
        if len(lane_lines) == 1:
            x1, _, x2, _ = lane_lines[0]
            x_offset = float(x2 - x1)
        else:
            _, _, left_x2, _ = lane_lines[0]
            _, _, right_x2, _ = lane_lines[1]
            mid = width * 0.5
            x_offset = 0.5 * (left_x2 + right_x2) - mid

        y_offset = max(1.0, float(y_bot - y_top))
        angle_rad = math.atan2(x_offset, y_offset)
        angle_deg = math.degrees(angle_rad) + 90.0
        return float(np.clip(angle_deg, 45.0, 135.0))

    def _stabilize_steering_angle(
        self,
        curr_angle: float,
        new_angle: float,
        num_lines: int,
    ) -> float:
        max_dev = self.max_angle_dev_two_lines if num_lines >= 2 else self.max_angle_dev_one_line
        diff = new_angle - curr_angle
        if abs(diff) > max_dev:
            return curr_angle + max_dev * (1.0 if diff > 0 else -1.0)
        return new_angle


def draw_deeppicar_overlay(
    frame_bgr: np.ndarray,
    res: DeepPiCarResult,
    mode_label: str = "MANUAL",
) -> np.ndarray:
    """Draw DeepPiCar's detected lane lines (green) + stabilized heading line (yellow)."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # Detected left & right averaged lane lines
    for x1, y1, x2, y2 in res.lane_lines:
        cv2.line(out, (x1, y1), (x2, y2), (0, 255, 0), 4, cv2.LINE_AA)

    # Heading vector from bottom-center at `steering_angle_deg`
    rad = math.radians(res.steering_angle_deg)
    x1, y1 = w // 2, h
    y2 = int(h * 0.62)
    dx = (y1 - y2) / math.tan(rad) if abs(math.tan(rad)) > 1e-3 else 0.0
    x2 = int(np.clip(x1 - dx, 0, w - 1))
    cv2.line(out, (x1, y1), (x2, y2), (0, 255, 255), 5, cv2.LINE_AA)

    txt = (
        f"Mode: {mode_label} | DeepPiCar | Lines:{len(res.lane_lines)} | "
        f"Angle:{res.steering_angle_deg:5.1f}deg | Wheel:{res.wheel_pct:3.0f}%"
    )
    status_color = (0, 255, 0) if mode_label == "AUTO" else (0, 255, 255)
    cv2.putText(out, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2, cv2.LINE_AA)
    return out
