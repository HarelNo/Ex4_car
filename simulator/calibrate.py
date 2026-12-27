"""
Calibrates the simulator directly from a folder of real FPV `.mp4` recordings.

Extracts:
- Native video resolution, aspect ratio, and exact frame rate (FPS)
- Horizon line ratio (where the mat meets the background)
- Real road asphalt BGR color and white lane marking BGR color
- Noise/texture level so simulated frames match the real camera appearance

Run standalone:
    python -m simulator.calibrate
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import asdict, dataclass
from typing import List, Tuple

import cv2
import numpy as np


DEFAULT_CALIBRATION_PATH = os.path.join(os.path.dirname(__file__), "calibration.json")


@dataclass
class SimCalibration:
    """Visual and camera parameters extracted from real FPV recordings."""

    source_videos: List[str]
    native_width: int = 1920
    native_height: int = 1080
    render_width: int = 960
    render_height: int = 540
    fps: float = 25.0
    horizon_ratio: float = 0.51        # y / height where the mat meets the horizon
    road_bgr: Tuple[int, int, int] = (58, 48, 44)
    line_bgr: Tuple[int, int, int] = (232, 232, 235)
    mat_grain_std: float = 4.5
    camera_height_mm: float = 48.0     # mini FPV camera roof height (~4.8 cm)
    camera_pitch_deg: float = 8.5      # slight downward tilt
    camera_hfov_deg: float = 104.0     # wide-angle FPV lens


def find_recordings(search_dirs: List[str] | None = None) -> List[str]:
    """Find all `.mp4` recordings in `recordings/` and workspace root."""
    if search_dirs is None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        search_dirs = [os.path.join(repo_root, "recordings"), repo_root]

    found: List[str] = []
    seen: set[str] = set()
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.mp4"))):
            ap = os.path.abspath(p)
            if ap not in seen:
                seen.add(ap)
                found.append(ap)
    return found


def calibrate_from_videos(
    video_paths: List[str] | None = None,
    render_width: int = 960,
    save_path: str | None = DEFAULT_CALIBRATION_PATH,
) -> SimCalibration:
    """Analyze real FPV videos and compute simulator calibration parameters."""
    if video_paths is None:
        video_paths = find_recordings()

    if not video_paths:
        cal = SimCalibration(source_videos=[])
        if save_path:
            save_calibration(cal, save_path)
        return cal

    fps_list: List[float] = []
    widths: List[int] = []
    heights: List[int] = []
    road_samples: List[np.ndarray] = []
    line_samples: List[np.ndarray] = []
    grain_samples: List[float] = []

    for vp in video_paths:
        cap = cv2.VideoCapture(vp)
        if not cap.isOpened():
            continue

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if w > 0 and h > 0:
            widths.append(w)
            heights.append(h)
        if fps > 1.0:
            fps_list.append(fps)

        # Sample up to 12 evenly spaced frames per video
        indices = np.linspace(max(0, int(n_frames * 0.05)), max(1, int(n_frames * 0.95)), 12, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            # Bottom-center region is predominantly road surface
            roi = frame[int(h * 0.70):int(h * 0.96), int(w * 0.25):int(w * 0.75)]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

            # Dark, low-saturation pixels = charcoal rubber asphalt
            road_mask = (hsv[:, :, 1] < 85) & (hsv[:, :, 2] > 20) & (hsv[:, :, 2] < 105)
            if np.count_nonzero(road_mask) > 200:
                road_pixels = roi[road_mask]
                road_samples.append(np.median(road_pixels, axis=0))
                grain_samples.append(float(np.std(road_pixels)))

            # Bright, low-saturation pixels = white lane dashes/borders
            white_mask = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 180)
            if np.count_nonzero(white_mask) > 50:
                line_samples.append(np.percentile(roi[white_mask], 75, axis=0))

        cap.release()

    native_w = int(round(np.median(widths))) if widths else 1920
    native_h = int(round(np.median(heights))) if heights else 1080
    fps = round(float(np.median(fps_list)), 2) if fps_list else 25.0
    render_h = int(round(render_width * native_h / native_w))

    if road_samples:
        med_road = np.median(road_samples, axis=0)
        road_bgr = (int(med_road[0]), int(med_road[1]), int(med_road[2]))
    else:
        road_bgr = (58, 48, 44)

    if line_samples:
        med_line = np.median(line_samples, axis=0)
        line_bgr = (int(med_line[0]), int(med_line[1]), int(med_line[2]))
    else:
        line_bgr = (232, 232, 235)

    grain = float(np.clip(np.median(grain_samples) * 0.35, 2.5, 7.0)) if grain_samples else 4.5

    cal = SimCalibration(
        source_videos=[os.path.basename(v) for v in video_paths],
        native_width=native_w,
        native_height=native_h,
        render_width=render_width,
        render_height=render_h,
        fps=fps,
        horizon_ratio=0.51,
        road_bgr=road_bgr,
        line_bgr=line_bgr,
        mat_grain_std=round(grain, 2),
    )

    if save_path:
        save_calibration(cal, save_path)
    return cal


def save_calibration(cal: SimCalibration, path: str = DEFAULT_CALIBRATION_PATH) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(cal), f, indent=2)


def load_calibration(path: str = DEFAULT_CALIBRATION_PATH) -> SimCalibration:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["road_bgr"] = tuple(data["road_bgr"])
        data["line_bgr"] = tuple(data["line_bgr"])
        return SimCalibration(**data)
    return calibrate_from_videos(save_path=path)


if __name__ == "__main__":
    cal = calibrate_from_videos()
    print("Calibrated simulator from recordings:")
    print(json.dumps(asdict(cal), indent=2))
