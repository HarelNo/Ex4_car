"""
Fast perspective (homography) FPV camera renderer.

Projects the top-down racing mat through a pinhole camera mounted on the roof
of the mini RC car (calibrated to the real recordings' FOV, height, pitch, and
horizon ratio). Above the horizon, renders a clean distraction-free neutral
background so the road, lanes, and car controls are the sole focus.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from simulator.calibrate import SimCalibration
from simulator.physics import CarState
from simulator.track import RaceTrack


class FPVRenderer:
    """Renders realistic FPV camera frames from (track, car_state)."""

    def __init__(self, track: RaceTrack, calibration: SimCalibration) -> None:
        self.track = track
        self.cal = calibration
        self.w = int(calibration.render_width)
        self.h = int(calibration.render_height)

        # Pinhole camera intrinsics from horizontal FOV
        hfov = math.radians(calibration.camera_hfov_deg)
        self.fx = (self.w * 0.5) / math.tan(hfov * 0.5)
        self.fy = self.fx
        self.cx = self.w * 0.5
        # Camera calibrated directly to logs/real_car_20261223_121517:
        # 24 mm above ground, 0° level forward pitch, horizon at 62% frame height, 104° HFOV
        self.cam_height_mm = float(calibration.camera_height_mm)
        self.pitch_rad = math.radians(calibration.camera_pitch_deg)

        # Place principal point so the true vanishing line (horizon) lands at horizon_ratio * h
        self.horizon_y = int(round(self.h * calibration.horizon_ratio))
        self.cy = self.horizon_y + self.fy * math.tan(self.pitch_rad)
        self.K = np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        # Precompute clean neutral background (gradient wall above horizon)
        self._bg = self._make_clean_background()

    def _make_clean_background(self) -> np.ndarray:
        """Neutral uncluttered studio background above the horizon."""
        bg = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        horizon_y = self.horizon_y
        for y in range(self.h):
            if y < horizon_y:
                t = y / max(1, horizon_y)
                # Soft warm-gray gradient
                b = int(175 - 35 * t)
                g = int(182 - 32 * t)
                r = int(188 - 30 * t)
                bg[y, :] = (b, g, r)
            else:
                bg[y, :] = (32, 30, 30)
        return bg

    def _ground_to_image_homography(self, state: CarState) -> np.ndarray:
        """
        Compute 3x3 homography H mapping top-down mat coordinates (x_mm, y_mm, 1)
        to FPV image pixel coordinates (u, v, 1).

        Camera frame convention:
        - +Z_cam: forward along car heading (pitched slightly downward by pitch_rad)
        - +X_cam: right of car
        - +Y_cam: downward in image
        """
        cos_y = math.cos(state.heading_rad)
        sin_y = math.sin(state.heading_rad)

        # World (+x, +y, +z_down) -> Car-level frame (X_right, Y_down, Z_forward)
        # Forward unit vector in world: (cos_y, sin_y, 0)
        # Right unit vector in world:   (-sin_y, cos_y, 0)
        # Down unit vector in world:    (0, 0, 1)
        R_yaw = np.array(
            [
                [-sin_y, cos_y, 0.0],
                [0.0, 0.0, 1.0],
                [cos_y, sin_y, 0.0],
            ],
            dtype=np.float64,
        )

        # Pitch camera downward by pitch_rad around X_cam
        cp = math.cos(self.pitch_rad)
        sp = math.sin(self.pitch_rad)
        R_pitch = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cp, -sp],
                [0.0, sp, cp],
            ],
            dtype=np.float64,
        )

        R = R_pitch @ R_yaw

        # Camera sits at (car_x, car_y, -cam_height_mm) in world (z=0 is ground, z<0 is above)
        cam_pos = np.array([state.x_mm, state.y_mm, -self.cam_height_mm], dtype=np.float64)
        t = -R @ cam_pos

        # For ground plane points [X_mm, Y_mm, 0, 1]^T, projection is K @ [r1, r2, t].
        # Since track.map_bgr is stored at `px_per_mm` pixels per mm, map_px -> world_mm scales by 1/s.
        H_world_to_img = self.K @ np.column_stack([R[:, 0], R[:, 1], t])
        inv_s = 1.0 / self.track.px_per_mm
        S_map_to_world = np.diag([inv_s, inv_s, 1.0])
        return H_world_to_img @ S_map_to_world

    def render(self, state: CarState) -> np.ndarray:
        """Render one raw BGR FPV frame at (self.w, self.h)."""
        H = self._ground_to_image_homography(state)

        # Warp top-down track map into the FPV camera view (gray floor outside mat)
        warped = cv2.warpPerspective(
            self.track.map_bgr,
            H,
            (self.w, self.h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(111, 114, 113),
        )

        # Composite ground plane below the true vanishing line onto the clean background
        horizon_y = self.horizon_y + 2
        frame = self._bg.copy()
        frame[horizon_y:, :] = warped[horizon_y:, :]

        # Subtle horizon anti-aliasing blend strip (3 px)
        if 2 <= horizon_y < self.h - 2:
            frame[horizon_y - 1:horizon_y + 2, :] = cv2.GaussianBlur(
                frame[horizon_y - 1:horizon_y + 2, :], (1, 3), 0
            )

        return frame

    def render_minimap(self, state: CarState, width: int = 320) -> np.ndarray:
        """Render a top-down minimap showing the car's position & heading (for visualization)."""
        scale = width / float(self.track.width_mm)
        height = int(round(self.track.height_mm * scale))
        mini = cv2.resize(self.track.map_bgr, (width, height), interpolation=cv2.INTER_AREA)

        cx = int(round(state.x_mm * scale))
        cy = int(round(state.y_mm * scale))
        hx = int(round((state.x_mm + 40.0 * math.cos(state.heading_rad)) * scale))
        hy = int(round((state.y_mm + 40.0 * math.sin(state.heading_rad)) * scale))

        cv2.circle(mini, (cx, cy), 5, (0, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.arrowedLine(mini, (cx, cy), (hx, hy), (0, 255, 0), 2, tipLength=0.4)
        return mini
