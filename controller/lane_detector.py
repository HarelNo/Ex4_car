"""
Real-time OpenCV road-ahead detector explicitly separating:
  1. Constant (SOLID) outer limiting lines  -> `solid_mask` (tall unbroken strokes)
  2. Partial (DASHED) middle line           -> `dash_mask`  (short separated dashes)

Uses a 100% color-agnostic 2-sided ridge filter (works on black-on-pink,
white-on-charcoal, black-on-white, simulator, or any contrasting track) and
global road-evidence scoring (`[Solid | Dash | Solid]` > `[Dash | Solid]` >
`[Solid | Solid]` > isolated dash) so stray floor cracks/shadows can never
hijack the road lock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class LaneDetectionResult:
    """Detected road-ahead geometry on a single FPV frame."""

    center_points: List[Tuple[int, int]]            # Smooth yellow middle line (x, y)
    left_points: List[Tuple[int, int]] = field(default_factory=list)   # Left constant sideline
    right_points: List[Tuple[int, int]] = field(default_factory=list)  # Right constant sideline
    dash_points: List[Tuple[int, int]] = field(default_factory=list)   # Partial middle-dash hits
    near_error: float = 0.0                         # Normalized lateral offset [-1..+1] at near lookahead
    far_error: float = 0.0                          # Normalized lateral offset [-1..+1] at far lookahead
    curvature: float = 0.0                          # Lookahead bend magnitude [0..1+]
    confidence: float = 0.0                         # 0.0 .. 1.0 detection quality
    has_left: bool = False
    has_center: bool = False
    has_right: bool = False
    white_mask: Optional[np.ndarray] = None         # Binary ROI mask for debug visualization


class LaneDetector:
    """
    Color-agnostic 2-sided ridge + Solid-vs-Dashed 3-line road detector.
    """

    def __init__(
        self,
        roi_top_ratio: float = 0.62,
        roi_bottom_ratio: float = 0.96,
        num_scanlines: int = 16,
        ema_alpha: float = 0.52,
    ) -> None:
        self.roi_top_ratio = roi_top_ratio
        self.roi_bottom_ratio = roi_bottom_ratio
        self.num_scanlines = num_scanlines
        self.ema_alpha = ema_alpha

        self._smooth_coeffs: Optional[np.ndarray] = None
        self._smooth_width_scale: float = 1.0
        self._road_vx: float = 0.0                # Normalized horizontal drift per frame
        self._last_near_err = 0.0
        self._last_far_err = 0.0
        self._missed_frames = 0
        self._reacquire_coeffs: Optional[np.ndarray] = None
        self._reacquire_streak: int = 0

    def reset(self) -> None:
        self._smooth_coeffs = None
        self._smooth_width_scale = 1.0
        self._road_vx = 0.0
        self._last_near_err = 0.0
        self._last_far_err = 0.0
        self._missed_frames = 0
        self._reacquire_coeffs = None
        self._reacquire_streak = 0

    @staticmethod
    def _extract_line_mask(roi_bgr: np.ndarray) -> np.ndarray:
        """
        Color-agnostic 2-sided RIDGE lane-line extractor.
        A true lane line contrasts sharply against BOTH its left and right neighbors,
        with similar road luminance on both sides (rejecting mat edges, walls, shadows).
        """
        roi_h, roi_w = roi_bgr.shape[:2]
        bgr_s = cv2.GaussianBlur(roi_bgr, (3, 3), 0).astype(np.int16)
        gray_s = cv2.cvtColor(bgr_s.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.int16)

        bright_ridge = np.zeros((roi_h, roi_w), dtype=bool)
        dark_ridge = np.zeros((roi_h, roi_w), dtype=bool)

        for d in (max(6, int(round(roi_w * 0.015))), max(14, int(round(roi_w * 0.032)))):
            # Horizontal 2-sided ridge (vertical / diagonal lane lines)
            left_n = np.pad(gray_s[:, :-d], ((0, 0), (d, 0)), mode="edge")
            right_n = np.pad(gray_s[:, d:], ((0, 0), (0, d)), mode="edge")
            left_c = np.pad(bgr_s[:, :-d, :], ((0, 0), (d, 0), (0, 0)), mode="edge")
            right_c = np.pad(bgr_s[:, d:, :], ((0, 0), (0, d), (0, 0)), mode="edge")
            same_h = np.max(np.abs(left_c - right_c), axis=2) < 36

            bright_ridge |= same_h & ((gray_s - left_n) > 15) & ((gray_s - right_n) > 15)
            dark_ridge |= same_h & ((left_n - gray_s) > 16) & ((right_n - gray_s) > 16)

        # Vertical 2-sided ridge (detects nearly-horizontal 90° corner lines!)
        dv = max(5, int(round(roi_h * 0.06)))
        top_n = np.pad(gray_s[:-dv, :], ((dv, 0), (0, 0)), mode="edge")
        bot_n = np.pad(gray_s[dv:, :], ((0, dv), (0, 0)), mode="edge")
        top_c = np.pad(bgr_s[:-dv, :, :], ((dv, 0), (0, 0), (0, 0)), mode="edge")
        bot_c = np.pad(bgr_s[dv:, :, :], ((0, dv), (0, 0), (0, 0)), mode="edge")
        same_v = np.max(np.abs(top_c - bot_c), axis=2) < 36
        bright_ridge |= same_v & ((gray_s - top_n) > 16) & ((gray_s - bot_n) > 16)
        dark_ridge |= same_v & ((top_n - gray_s) > 18) & ((bot_n - gray_s) > 18)

        bright_mask = bright_ridge.astype(np.uint8) * 255
        dark_mask = dark_ridge.astype(np.uint8) * 255

        # Auto-select polarity purely from road luminance (zero color/hue assumptions)
        sample = gray_s[int(roi_h * 0.35):int(roi_h * 0.95), int(roi_w * 0.20):int(roi_w * 0.80)]
        road_luma = float(np.median(sample)) if sample.size else 80.0

        if road_luma < 95.0:
            line_mask = bright_mask
        else:
            dark_count = int(np.count_nonzero(dark_mask))
            bright_count = int(np.count_nonzero(bright_mask))
            line_mask = dark_mask if dark_count >= max(80, int(0.35 * bright_count)) else bright_mask

        line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return line_mask

    @staticmethod
    def _split_solid_and_dashed(white_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Separate connected line components into:
        - `solid_mask`: long continuous strokes (constant left/right sidelines)
        - `dash_mask` : shorter disconnected blobs (partial middle dashes)
        """
        roi_h, roi_w = white_mask.shape[:2]
        solid_mask = np.zeros_like(white_mask)
        dash_mask = np.zeros_like(white_mask)

        # Heal tiny 2-4 px crease/anti-aliasing breaks in solid sidelines (never bridges 15-40 px dash gaps!)
        healed = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(healed, connectivity=8)

        # Require genuinely long stroke for solid sideline so large close-up dashes stay in dash_mask
        solid_min_h = max(20, int(round(roi_h * 0.30)))
        solid_min_diag = max(44.0, float(roi_h) * 0.52)

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 10:
                continue
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            diag = float(np.hypot(bw, bh))

            if bw > roi_w * 0.70 and bh < roi_h * 0.18:
                continue

            if bh >= solid_min_h or diag >= solid_min_diag:
                solid_mask[(labels == lbl) & (white_mask > 0)] = 255
            else:
                dash_mask[(labels == lbl) & (white_mask > 0)] = 255

        return solid_mask, dash_mask

    def detect(self, frame_bgr: np.ndarray, return_mask: bool = False) -> LaneDetectionResult:
        h, w = frame_bgr.shape[:2]
        y_top = int(round(h * self.roi_top_ratio))
        y_bot = int(round(h * self.roi_bottom_ratio))
        roi = frame_bgr[y_top:y_bot, :]
        roi_h = roi.shape[0]

        # 1. Color-agnostic 2-sided ridge mask + Solid-vs-Dashed separation
        white_mask = self._extract_line_mask(roi)
        solid_mask, dash_mask = self._split_solid_and_dashed(white_mask)

        # 2. Global road-evidence scoring per scanline (never gets trapped on stray floor cracks!)
        scan_ys = np.linspace(roi_h - 5, 5, self.num_scanlines, dtype=int)
        center_obs: List[Tuple[float, float, float]] = []  # (x_norm, t_norm, weight)
        width_ratios: List[float] = []
        dash_hits: List[Tuple[int, int]] = []
        left_hits = 0
        right_hits = 0

        # Remembered road context: kept alive up to 15 missed frames (~0.60s) through turns
        # so the detector never forgets its current road and jumps onto an unrelated lane!
        has_prev = self._smooth_coeffs is not None and self._missed_frames < 15
        drift_steps = min(self._missed_frames + 1, 4)
        running_x: Optional[float] = None
        running_dx: float = 0.0

        for sy in scan_ys:
            t_norm = sy / max(1.0, float(roi_h - 1))  # 0.0 far .. 1.0 near
            base_w = w * (0.18 + 0.84 * t_norm)
            expected_w = base_w * self._smooth_width_scale
            half_exp = 0.5 * expected_w
            full_y = y_top + int(sy)

            y0 = max(0, sy - 3)
            y1 = min(roi_h, sy + 4)
            dash_peaks = self._find_segments(dash_mask[y0:y1, :].max(axis=0), min_width=2, max_width=int(w * 0.10))
            solid_peaks = self._find_segments(solid_mask[y0:y1, :].max(axis=0), min_width=2, max_width=int(w * 0.12))

            # Predicted x of the REMEMBERED road at this scanline
            if has_prev:
                pred_x_norm = self._eval_norm_poly(self._smooth_coeffs, t_norm) + self._road_vx * drift_steps
                pred_x = float(np.clip(pred_x_norm * w, w * 0.06, w * 0.94))
            else:
                pred_x = w * 0.5

            # Reference x for continuity tie-breaking
            if running_x is not None:
                ref_x = float(np.clip(running_x + running_dx, w * 0.04, w * 0.96))
            else:
                ref_x = pred_x

            # Build ALL scored candidates on this scanline:
            # (score, center_x, weight, is_dash, has_l, has_r, span_or_none)
            candidates: List[Tuple[float, float, float, bool, bool, bool, Optional[float]]] = []

            # Strict paired-line evidence: accept [Solid | Dash | Solid] (straights) AND
            # [Solid | Dash] / [Dash | Solid] (sharp turns where the inner sideline exits frame).
            # Never accept isolated dashes or single lines from distant office interference!
            for d_p in dash_peaks:
                l_solids = [p for p in solid_peaks if 0.18 * expected_w <= (d_p - p) <= 0.90 * expected_w]
                r_solids = [p for p in solid_peaks if 0.18 * expected_w <= (p - d_p) <= 0.90 * expected_w]
                l_s = max(l_solids) if l_solids else None
                r_s = min(r_solids) if r_solids else None

                if l_s is not None and r_s is not None and (0.45 * expected_w <= (r_s - l_s) <= 1.75 * expected_w):
                    # GOLD STANDARD: [Solid | Dash | Solid] — strongly prioritize the dashed middle line
                    c_x = 0.82 * d_p + 0.18 * (0.5 * (l_s + r_s))
                    prox = max(0.0, 1.0 - abs(c_x - ref_x) / (w * 0.5))
                    candidates.append((5.5 + 0.8 * prox, c_x, 4.8, True, True, True, r_s - l_s))
                elif l_s is not None or r_s is not None:
                    # CORNER LOCK: [Solid | Dash] or [Dash | Solid] (inner edge exited frame in turn)
                    span = 2.0 * (d_p - l_s) if l_s is not None else 2.0 * (r_s - d_p)
                    prox = max(0.0, 1.0 - abs(d_p - ref_x) / (w * 0.45))
                    candidates.append((3.8 + 0.8 * prox, d_p, 3.2, True, l_s is not None, r_s is not None, span))

            # Allow [Solid | Solid] only inside dash gaps when a real road pair brackets the lane
            if not candidates:
                for i in range(len(solid_peaks) - 1):
                    for k in range(i + 1, len(solid_peaks)):
                        l_s, r_s = solid_peaks[i], solid_peaks[k]
                        span = r_s - l_s
                        if 0.50 * expected_w <= span <= 1.65 * expected_w:
                            mid = 0.5 * (l_s + r_s)
                            prox = max(0.0, 1.0 - abs(mid - ref_x) / (w * 0.45))
                            candidates.append((2.8 + 0.8 * prox, mid, 2.5, False, True, True, span))

            if not candidates:
                continue

            # Pick the highest-evidence candidate with STRICT road-context continuity:
            # - Once locked on this frame (`running_x` set): scanline-to-scanline continuity (<= 16% w)
            # - For the first anchor scanline (`running_x` None):
            #     * If we have an active remembered road (`has_prev`): candidate MUST stay within a
            #       tight spatial gate around `pred_x` (18% w when locked, widening gently by +2% per
            #       missed frame up to 34% w) so it CANNOT teleport to an adjacent unrelated road!
            #     * If unlocked (initial lock or after >15 missed frames): only anchor near bottom center.
            if running_x is not None:
                candidates = [c for c in candidates if abs(c[1] - ref_x) <= w * 0.16]
                if not candidates:
                    continue
            else:
                if t_norm < 0.35:
                    continue
                if has_prev:
                    ctx_gate = w * min(0.34, 0.18 + 0.02 * self._missed_frames)
                    candidates = [c for c in candidates if abs(c[1] - pred_x) <= ctx_gate]
                else:
                    candidates = [c for c in candidates if abs(c[1] - w * 0.5) <= w * 0.32]
                if not candidates:
                    continue

            best = max(candidates, key=lambda item: item[0])
            score, chosen_c, weight, is_dash, has_l, has_r, span = best

            center_obs.append((chosen_c / float(w), t_norm, weight))
            if is_dash:
                dash_hits.append((int(round(chosen_c)), full_y))
            if has_l:
                left_hits += 1
            if has_r:
                right_hits += 1
            if span is not None:
                width_ratios.append(float(np.clip(span / max(1.0, base_w), 0.65, 1.45)))

            if running_x is not None:
                step_dx = chosen_c - running_x
                running_dx = 0.60 * running_dx + 0.40 * float(np.clip(step_dx, -w * 0.08, w * 0.08))
            running_x = chosen_c

        # Road lock gate: accept dashed middle line paired with >=1 constant sideline,
        # OR both constant sidelines (e.g. re-entering track during a dash gap!).
        has_valid_road = (
            (len(dash_hits) >= 1 and (left_hits >= 2 or right_hits >= 2))
            or (left_hits >= 3 and right_hits >= 3)
        )
        confidence = (len(center_obs) / float(self.num_scanlines)) if has_valid_road else 0.0

        # 3. Fit regularized quadratic + STRICT Road-Context Continuity Gate
        accepted_road = False
        if has_valid_road and len(center_obs) >= 3:
            new_coeffs = self._fit_regularized_poly(center_obs)

            if self._smooth_coeffs is None:
                # Unlocked: accept immediately on very first frame, or require 3 consistent frames
                # after a full loss so stray 1-frame glints never hijack the lock.
                if self._missed_frames == 0:
                    self._smooth_coeffs = new_coeffs
                    self._road_vx = 0.0
                    self._reacquire_coeffs = None
                    self._reacquire_streak = 0
                    accepted_road = True
                else:
                    if (
                        self._reacquire_coeffs is not None
                        and abs(self._eval_norm_poly(new_coeffs, 0.72) - self._eval_norm_poly(self._reacquire_coeffs, 0.72)) <= 0.14
                    ):
                        self._reacquire_streak += 1
                    else:
                        self._reacquire_streak = 1
                    self._reacquire_coeffs = new_coeffs
                    if self._reacquire_streak >= 3:
                        self._smooth_coeffs = new_coeffs
                        self._road_vx = 0.0
                        self._missed_frames = 0
                        self._reacquire_coeffs = None
                        self._reacquire_streak = 0
                        accepted_road = True
            else:
                # Actively locked onto a road: verify continuity with the remembered road!
                pred_near = self._eval_norm_poly(self._smooth_coeffs, 0.72) + self._road_vx * drift_steps
                pred_mid = self._eval_norm_poly(self._smooth_coeffs, 0.40) + self._road_vx * drift_steps
                new_near = self._eval_norm_poly(new_coeffs, 0.72)
                new_mid = self._eval_norm_poly(new_coeffs, 0.40)

                max_near_jump = min(0.32, 0.18 + 0.015 * self._missed_frames)
                max_mid_jump = min(0.40, 0.24 + 0.02 * self._missed_frames)

                if abs(new_near - pred_near) <= max_near_jump and abs(new_mid - pred_mid) <= max_mid_jump:
                    # Continuous with our remembered road -> update position & drift velocity
                    prev_near = self._eval_norm_poly(self._smooth_coeffs, 0.72)
                    obs_vx = float(np.clip((new_near - prev_near) / max(1, self._missed_frames + 1), -0.06, 0.06))
                    self._road_vx = 0.65 * self._road_vx + 0.35 * obs_vx

                    if self._missed_frames >= 3:
                        self._smooth_coeffs = new_coeffs
                    else:
                        alpha = self.ema_alpha * min(1.0, 0.55 + confidence)
                        self._smooth_coeffs = (1.0 - alpha) * self._smooth_coeffs + alpha * new_coeffs
                    self._missed_frames = 0
                    self._reacquire_coeffs = None
                    self._reacquire_streak = 0
                    accepted_road = True
                else:
                    # REJECT sudden jump to an unrelated lane with no context!
                    # Only switch if the car genuinely lost the old road and sees the new one consistently.
                    self._missed_frames += 1
                    self._road_vx *= 0.80
                    if self._missed_frames >= 15:
                        self._smooth_coeffs = None
                        self._smooth_width_scale = 1.0
                        self._road_vx = 0.0

            if accepted_road and width_ratios:
                med_wr = float(np.median(width_ratios))
                self._smooth_width_scale = 0.85 * self._smooth_width_scale + 0.15 * med_wr
        else:
            self._missed_frames += 1
            self._road_vx *= 0.80
            if self._missed_frames >= 15:
                # Truly off-track for >0.60s -> release old road lock cleanly
                self._smooth_coeffs = None
                self._smooth_width_scale = 1.0
                self._road_vx = 0.0

        # Immediately report NO ROAD when road lock is lost or a context-less jump was rejected
        if not accepted_road or self._smooth_coeffs is None:
            return LaneDetectionResult(
                center_points=[],
                left_points=[],
                right_points=[],
                dash_points=dash_hits,
                near_error=self._last_near_err,
                far_error=self._last_far_err,
                curvature=abs(self._last_far_err - self._last_near_err),
                confidence=0.0,
                has_left=left_hits >= 2,
                has_center=len(dash_hits) >= 2,
                has_right=right_hits >= 2,
                white_mask=white_mask if return_mask else None,
            )

        # 4. Build smooth polylines for middle line and left/right constant sidelines
        coeffs = self._smooth_coeffs
        t_vals = np.linspace(1.0, 0.05, 24)
        center_points: List[Tuple[int, int]] = []
        left_points: List[Tuple[int, int]] = []
        right_points: List[Tuple[int, int]] = []

        for t_v in t_vals:
            y_px = int(round(y_top + t_v * (roi_h - 1)))
            cx_px = self._eval_norm_poly(coeffs, float(t_v)) * w
            half_w_px = 0.5 * w * (0.18 + 0.84 * float(t_v)) * self._smooth_width_scale

            center_points.append((int(round(float(np.clip(cx_px, 0, w - 1)))), y_px))
            left_points.append((int(round(float(np.clip(cx_px - half_w_px, 0, w - 1)))), y_px))
            right_points.append((int(round(float(np.clip(cx_px + half_w_px, 0, w - 1)))), y_px))

        # Measure near (t=0.76 -> ~7 cm ahead, right on the dashed middle line)
        # and corner lookahead (t=0.24 -> ~21 cm ahead: late enough to not cut early,
        # early enough to beat the ~240 ms Wi-Fi lag into 90°/180° turns).
        near_x_norm = self._eval_norm_poly(coeffs, 0.74)
        far_x_norm = self._eval_norm_poly(coeffs, 0.15)
        near_err = float(np.clip((near_x_norm - 0.5) * 2.0, -1.0, 1.0))
        far_err = float(np.clip((far_x_norm - 0.5) * 2.0, -1.0, 1.0))
        curvature = float(abs(far_err - near_err))

        if confidence >= 0.25:
            self._last_near_err = near_err
            self._last_far_err = far_err

        return LaneDetectionResult(
            center_points=center_points,
            left_points=left_points,
            right_points=right_points,
            dash_points=dash_hits,
            near_error=near_err,
            far_error=far_err,
            curvature=curvature,
            confidence=confidence,
            has_left=left_hits >= 2,
            has_center=len(dash_hits) >= 1,
            has_right=right_hits >= 2,
            white_mask=white_mask if return_mask else None,
        )

    @staticmethod
    def _eval_norm_poly(coeffs: np.ndarray, t: float) -> float:
        u = t - 1.0
        return float(coeffs[0] * u * u + coeffs[1] * u + coeffs[2])

    @staticmethod
    def _fit_regularized_poly(obs: List[Tuple[float, float, float]]) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float64)
        xs = arr[:, 0]
        u = arr[:, 1] - 1.0
        ws = arr[:, 2]

        def solve(x_in, u_in, w_in):
            X = np.column_stack([u_in * u_in, u_in, np.ones_like(u_in)])
            W = np.diag(w_in)
            reg = np.diag([0.7, 0.06, 0.0])
            A = X.T @ W @ X + reg
            b = X.T @ W @ x_in
            return np.linalg.solve(A, b)

        coeffs = solve(xs, u, ws)
        pred = coeffs[0] * u * u + coeffs[1] * u + coeffs[2]
        inliers = np.abs(xs - pred) < 0.08
        if np.count_nonzero(inliers) >= 3:
            coeffs = solve(xs[inliers], u[inliers], ws[inliers])

        coeffs[0] = float(np.clip(coeffs[0], -0.45, 0.45))
        coeffs[1] = float(np.clip(coeffs[1], -0.75, 0.75))
        coeffs[2] = float(np.clip(coeffs[2], 0.08, 0.92))
        return coeffs

    @staticmethod
    def _find_segments(
        binary_1d: np.ndarray,
        min_width: int = 2,
        max_width: int = 110,
    ) -> List[float]:
        """Return center x-coordinates of contiguous non-zero runs in a 1D array."""
        nz = (binary_1d > 0).astype(np.int8)
        padded = np.concatenate([[0], nz, [0]])
        diffs = np.diff(padded)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        centers: List[float] = []
        for s, e in zip(starts, ends):
            width = e - s
            if min_width <= width <= max_width:
                centers.append(0.5 * (s + e - 1))
        return centers
