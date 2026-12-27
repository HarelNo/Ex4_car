"""
Top-down racing mat & track geometry matching the physical Ex4 FPV RC track.

Physical dimensions:
- Racing mat: 1.00 m x 0.70 m (1000 mm x 700 mm)
- Texture resolution: 2 px per mm (2000 x 1400 px) for crisp close-up FPV rendering
- Road width: 120 mm (12 cm, half-width = 60 mm)
- Car half-width: 13 mm (~2.6 cm wide mini 1:76 RC car)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from simulator.calibrate import SimCalibration


def _catmull_rom_closed(control_pts: np.ndarray, samples_per_seg: int = 40) -> np.ndarray:
    """Generate a smooth closed Catmull-Rom spline through control points."""
    n = len(control_pts)
    pts = []
    for i in range(n):
        p0 = control_pts[(i - 1) % n]
        p1 = control_pts[i]
        p2 = control_pts[(i + 1) % n]
        p3 = control_pts[(i + 2) % n]
        for j in range(samples_per_seg):
            t = j / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            pts.append(pt)
    return np.asarray(pts, dtype=np.float64)


def _resample_uniform(pts: np.ndarray, step_mm: float = 3.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Resample a closed polyline at uniform arc-length intervals."""
    closed = np.vstack([pts, pts[0]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    n_samples = max(120, int(round(total_len / step_mm)))
    s_new = np.linspace(0.0, total_len, n_samples, endpoint=False)
    xs = np.interp(s_new, cum, closed[:, 0])
    ys = np.interp(s_new, cum, closed[:, 1])
    return np.column_stack([xs, ys]), s_new, total_len


@dataclass
class TrackQuery:
    """Nearest centerline projection result for a world point (x_mm, y_mm)."""

    index: int
    progress: float          # 0.0 .. 1.0 along lap
    signed_offset_mm: float  # +right, -left relative to travel direction
    abs_offset_mm: float
    heading_rad: float       # tangent heading of track at nearest point
    is_out_of_lane: bool


class RaceTrack:
    """1.0 m x 0.70 m physical racing mat geometry and high-res top-down texture."""

    def __init__(self, calibration: SimCalibration) -> None:
        self.cal = calibration
        self.width_mm = 1000.0        # 1.00 m pink mat
        self.height_mm = 700.0        # 0.70 m pink mat
        self.px_per_mm = 2.0          # 2000 x 1400 px sharp texture
        self.road_half_width_mm = 70.0  # 14.0 cm road width (matched to 121517 perspective!)
        self.car_half_width_mm = 13.0   # ~2.6 cm wide mini RC car

        # Smooth closed track inside 1000 mm x 700 mm (1.0 m x 0.70 m)
        # Only normal, wide 90-degree corners (no sharp hairpins or tight chicanes)
        control = np.array(
            [
                [145.0, 500.0],   # Bottom of left main straight
                [145.0, 350.0],   # Start/finish straight
                [145.0, 200.0],   # Approaching top-left 90° corner
                [265.0, 115.0],   # Top straight entry
                [500.0, 115.0],   # Top straight center
                [735.0, 115.0],   # Approaching top-right 90° corner
                [855.0, 200.0],   # Right straight entry
                [855.0, 350.0],   # Right straight center
                [855.0, 500.0],   # Approaching bottom-right 90° corner
                [735.0, 585.0],   # Bottom straight entry
                [500.0, 585.0],   # Bottom straight center
                [265.0, 585.0],   # Approaching bottom-left 90° corner
            ],
            dtype=np.float64,
        )

        raw_curve = _catmull_rom_closed(control, samples_per_seg=45)
        self.centerline, self.arc_lengths, self.total_length_mm = _resample_uniform(
            raw_curve, step_mm=3.0
        )

        # Precompute unit tangents, right-hand normals, and curvature at each sample
        nxt = np.roll(self.centerline, -1, axis=0)
        prv = np.roll(self.centerline, 1, axis=0)
        tangents = nxt - prv
        norms = np.hypot(tangents[:, 0], tangents[:, 1])[:, None] + 1e-9
        self.tangents = tangents / norms
        self.normals = np.column_stack([-self.tangents[:, 1], self.tangents[:, 0]])
        self.headings = np.arctan2(self.tangents[:, 1], self.tangents[:, 0])

        d_heading = np.unwrap(self.headings)
        self.curvature = np.abs(np.gradient(d_heading, 3.0))

        # Roll arrays so index 0 IS the start/finish line on the left main straight
        start_idx = int(np.argmin(np.hypot(self.centerline[:, 0] - 140.0, self.centerline[:, 1] - 390.0)))
        self.centerline = np.roll(self.centerline, -start_idx, axis=0)
        self.tangents = np.roll(self.tangents, -start_idx, axis=0)
        self.normals = np.roll(self.normals, -start_idx, axis=0)
        self.headings = np.roll(self.headings, -start_idx, axis=0)
        self.curvature = np.roll(self.curvature, -start_idx, axis=0)
        self.start_index = 0

        self.start_xy = (float(self.centerline[0, 0]), float(self.centerline[0, 1]))
        self.start_heading = float(self.headings[0])

        self.map_bgr = self._render_topdown_map()

    def query(self, x_mm: float, y_mm: float) -> TrackQuery:
        """Project (x_mm, y_mm) onto the nearest centerline point."""
        dx = self.centerline[:, 0] - x_mm
        dy = self.centerline[:, 1] - y_mm
        idx = int(np.argmin(dx * dx + dy * dy))

        rel_x = x_mm - self.centerline[idx, 0]
        rel_y = y_mm - self.centerline[idx, 1]
        signed_offset = float(rel_x * self.normals[idx, 0] + rel_y * self.normals[idx, 1])
        abs_offset = abs(signed_offset)
        progress = idx / float(len(self.centerline))
        out_of_lane = abs_offset > (self.road_half_width_mm - self.car_half_width_mm)

        return TrackQuery(
            index=idx,
            progress=progress,
            signed_offset_mm=signed_offset,
            abs_offset_mm=abs_offset,
            heading_rad=float(self.headings[idx]),
            is_out_of_lane=out_of_lane,
        )

    def _to_px(self, pts_mm: np.ndarray) -> np.ndarray:
        return np.round(pts_mm * self.px_per_mm).astype(np.int32)

    def _render_topdown_map(self) -> np.ndarray:
        """
        Render the 1.0 m x 0.70 m pink racing mat with solid black outer lines
        and a partial (dashed) black middle line — matching the user's real car recording.
        """
        s = self.px_per_mm
        h = int(round(self.height_mm * s))
        w = int(round(self.width_mm * s))
        road_bgr = self.cal.road_bgr       # Measured pink mat BGR: (146, 128, 190)
        line_bgr = self.cal.line_bgr       # Measured black line BGR: (22, 5, 35)
        floor_bgr = (111, 114, 113)        # Measured gray floor BGR

        # Gray floor surround with the pink mat covering the racing area
        canvas = np.full((h, w, 3), floor_bgr, dtype=np.uint8)
        margin = int(round(25.0 * s))
        cv2.rectangle(canvas, (margin, margin), (w - margin, h - margin), road_bgr, -1)

        pts_px = self._to_px(self.centerline)
        road_w_px = int(round(self.road_half_width_mm * 2.0 * s))

        # 1. Clean road surface (exact measured pink mat BGR)
        cv2.polylines(canvas, [pts_px], True, road_bgr, thickness=road_w_px, lineType=cv2.LINE_AA)

        # 2. Constant (solid) black left & right limiting lines (~3.5 mm wide)
        border_offset = self.road_half_width_mm - 3.0
        left_edge = self._to_px(self.centerline - border_offset * self.normals)
        right_edge = self._to_px(self.centerline + border_offset * self.normals)
        cv2.polylines(canvas, [left_edge], True, line_bgr, thickness=int(3.5 * s), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [right_edge], True, line_bgr, thickness=int(3.5 * s), lineType=cv2.LINE_AA)

        # 3. Partial (dashed) black middle line (~24 mm dash / ~24 mm gap, matching 121517)
        n = len(self.centerline)
        dash_len = 8
        gap_len = 8
        period = dash_len + gap_len
        for i in range(0, n, period):
            end_i = min(n - 1, i + dash_len)
            seg = self._to_px(self.centerline[i:end_i + 1])
            if len(seg) >= 2:
                cv2.polylines(canvas, [seg], False, line_bgr, thickness=int(3.5 * s), lineType=cv2.LINE_AA)

        # 4. Subtle mat grain matching the real camera sensor
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, self.cal.mat_grain_std, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return canvas
