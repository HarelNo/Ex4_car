"""
Standalone Road-Detection Viewer (`road_viewer.py`).

Pure visualization app — does NOT control the car autonomously!
- Drives the simulator purely via manual keyboard input (WASD, fixed turn rate).
- Passes each raw FPV frame to `LaneDetector` and displays ONLY where the
  detector sees the road ahead:
    * Cyan   : Left limiting line
    * Orange : Right limiting line
    * Yellow : Partial middle-dash hits + fitted middle line
    * Green  : Shaded drivable road corridor between the two limiting lines

Controls:
  M                            : Toggle MANUAL (WASD) <-> AUTO (viewer drives using its own advice)
  Hold A / D (or Left / Right) : Fixed constant turn rate (instant straight on release)
  Hold W / S (or Up / Down)    : Adjust speed (capped at 0.60 km/h)
  Space                        : Stop (or Pause in --video mode)
  V                            : Toggle white-line binary mask panel
  T                            : Toggle top-down minimap
  R                            : Reset car to start/finish line
  Q / Esc                      : Quit

Run:
    python road_viewer.py                                  # Over live simulator (manual WASD)
    python road_viewer.py --video "2026110811243200 (1).mp4"  # Over ANY .mp4 video file
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from controller.bc_pilot import BehavioralCloningPilot, draw_bc_overlay
from controller.deeppicar_follower import DeepPiCarFollower, draw_deeppicar_overlay
from controller.lane_detector import LaneDetectionResult, LaneDetector
from controller.video_backend import VideoFileBackend
from shared.interfaces import CarBackend, ControlCommand
from simulator.sim_backend import SimulatorBackend


LEFT_TURN_WHEEL = 15.0
RIGHT_TURN_WHEEL = 85.0
STRAIGHT_WHEEL = 50.0


def _is_key_down_win(vk_code: int) -> bool:
    import ctypes
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


# Remembers the last non-zero turn direction + sharp-turn commitment latch
# so during a sharp 90° turn the car stays insistent on the turn until it
# genuinely re-acquires the road ahead (instead of backing off on noisy frames).
_LAST_TURN_MEM: tuple[str, int, tuple[int, int, int], float] = ("HARD RIGHT", 2, (0, 140, 255), 100.0)
_TURN_LOCK_DIR: int = 0            # -1 = locked LEFT, +1 = locked RIGHT, 0 = normal tracking
_TURN_LOCK_FRAMES: int = 0
_TURN_REACQUIRE_STREAK: int = 0
_LAST_LANE_ID: int = -1
_LAST_REC_CACHE: Optional[tuple[str, int, tuple[int, int, int], float]] = None


def reset_turn_memory() -> None:
    global _LAST_TURN_MEM, _TURN_LOCK_DIR, _TURN_LOCK_FRAMES, _TURN_REACQUIRE_STREAK
    global _LAST_LANE_ID, _LAST_REC_CACHE
    _LAST_TURN_MEM = ("HARD RIGHT", 2, (0, 140, 255), 100.0)
    _TURN_LOCK_DIR = 0
    _TURN_LOCK_FRAMES = 0
    _TURN_REACQUIRE_STREAK = 0
    _LAST_LANE_ID = -1
    _LAST_REC_CACHE = None


def _recommend_turn(lane: LaneDetectionResult) -> tuple[str, int, tuple[int, int, int], float]:
    """
    Pure-Pursuit steering with insistent Sharp-Turn Commitment (`LOCK LEFT` / `LOCK RIGHT`):
    - On straights/gentle bends: critically-damped heading + middle-line centering.
    - On sharp corners (`|far_error| >= 0.34`): latches into full-lock turn and stays
      insistent until a clean, aligned road is genuinely re-acquired for 2 frames.
    - When road vision drops (`confidence < 0.18`): holds full lock in the last turn direction.
    """
    global _LAST_TURN_MEM, _TURN_LOCK_DIR, _TURN_LOCK_FRAMES, _TURN_REACQUIRE_STREAK
    global _LAST_LANE_ID, _LAST_REC_CACHE

    # Avoid double-advancing turn-lock counters if called twice on the exact same frame object
    lane_id = id(lane)
    if lane_id == _LAST_LANE_ID and _LAST_REC_CACHE is not None:
        return _LAST_REC_CACHE

    def _finish(res: tuple[str, int, tuple[int, int, int], float]) -> tuple[str, int, tuple[int, int, int], float]:
        global _LAST_LANE_ID, _LAST_REC_CACHE
        _LAST_LANE_ID = lane_id
        _LAST_REC_CACHE = res
        return res

    # 1. If currently committed to a sharp turn, stay insistent until the road ahead is back!
    if _TURN_LOCK_DIR != 0:
        _TURN_LOCK_FRAMES += 1
        road_reacquired = (
            lane.confidence >= 0.25
            and len(lane.center_points) >= 2
            and abs(lane.far_error) <= 0.30
            and abs(lane.near_error) <= 0.35
        )
        opposite_bend = (
            lane.confidence >= 0.35
            and len(lane.center_points) >= 2
            and abs(lane.far_error) >= 0.25
            and (1 if lane.far_error > 0 else -1) == -_TURN_LOCK_DIR
        )
        if road_reacquired or opposite_bend:
            _TURN_REACQUIRE_STREAK += 1
        else:
            _TURN_REACQUIRE_STREAK = 0

        # Release immediately once road is clearly back (1-2 frames) so the car always listens!
        if (_TURN_REACQUIRE_STREAK >= 1 and _TURN_LOCK_FRAMES >= 3) or _TURN_LOCK_FRAMES >= 28:
            _TURN_LOCK_DIR = 0
            _TURN_LOCK_FRAMES = 0
            _TURN_REACQUIRE_STREAK = 0
        else:
            lock_wheel = 0.0 if _TURN_LOCK_DIR < 0 else 100.0
            lock_lbl = "LOCK LEFT" if _TURN_LOCK_DIR < 0 else "LOCK RIGHT"
            lock_res = (lock_lbl, -2 if _TURN_LOCK_DIR < 0 else 2, (0, 100, 255), lock_wheel)
            _LAST_TURN_MEM = lock_res
            return _finish(lock_res)

    # 2. Road lost -> HOLD full mechanical lock in the last turn direction
    if lane.confidence < 0.18 or len(lane.center_points) < 2:
        prev_label, prev_dir, _, _ = _LAST_TURN_MEM
        hold_wheel = 0.0 if prev_dir < 0 else 100.0
        return _finish((f"HOLD {prev_label}", prev_dir, (0, 140, 255), hold_wheel))

    # 3. Sharp corner ahead -> latch into insistent TURN-LOCK only on genuine sharp bends (>= 0.40)
    if abs(lane.far_error) >= 0.40:
        _TURN_LOCK_DIR = -1 if lane.far_error < 0 else 1
        _TURN_LOCK_FRAMES = 1
        _TURN_REACQUIRE_STREAK = 0
        lock_wheel = 0.0 if _TURN_LOCK_DIR < 0 else 100.0
        lock_lbl = "LOCK LEFT" if _TURN_LOCK_DIR < 0 else "LOCK RIGHT"
        lock_res = (lock_lbl, -2 if _TURN_LOCK_DIR < 0 else 2, (0, 100, 255), lock_wheel)
        _LAST_TURN_MEM = lock_res
        return _finish(lock_res)

    # 4. Dashed-middle-line centering + heading alignment:
    #    - `0.62 * near_error` pulls the car firmly onto the dashed middle line on straights
    #    - `0.65 * road_dir` aligns heading smoothly without turning early or zigzagging
    road_dir = lane.far_error - lane.near_error
    if abs(lane.far_error) >= 0.26:
        score = 0.75 * lane.far_error + 0.25 * lane.near_error
    else:
        score = 0.65 * road_dir + 0.62 * lane.near_error

    wheel_pct = float(np.clip(50.0 + score * 95.0, 0.0, 100.0))

    if score <= -0.22:
        res = ("HARD LEFT", -2, (0, 180, 255), wheel_pct)
    elif score >= 0.22:
        res = ("HARD RIGHT", 2, (0, 140, 255), wheel_pct)
    elif score <= -0.07:
        res = ("TURN LEFT", -1, (0, 255, 255), wheel_pct)
    elif score >= 0.07:
        res = ("TURN RIGHT", 1, (0, 255, 255), wheel_pct)
    else:
        res = ("ON CENTER", 0, (0, 255, 0), 50.0)

    if res[1] != 0:
        _LAST_TURN_MEM = res
    return _finish(res)


def _draw_turn_banner(out: np.ndarray, lane: LaneDetectionResult) -> None:
    """Draw a clear top-center turn recommendation badge with directional arrow."""
    h, w = out.shape[:2]
    label, dir_code, color, wheel_pct = _recommend_turn(lane)

    box_w, box_h = 300, 66
    x0 = (w - box_w) // 2
    y0 = 46
    x1 = x0 + box_w
    y1 = y0 + box_h

    # Semi-transparent dark pill background
    panel = out.copy()
    cv2.rectangle(panel, (x0, y0), (x1, y1), (20, 20, 24), -1)
    cv2.addWeighted(panel, 0.72, out, 0.28, 0.0, out)
    cv2.rectangle(out, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)

    # Directional arrow on the left side of the badge
    ax, ay = x0 + 36, y0 + box_h // 2
    if dir_code < 0:
        cv2.arrowedLine(out, (ax + 16, ay), (ax - 18, ay), color, 4, tipLength=0.45)
    elif dir_code > 0:
        cv2.arrowedLine(out, (ax - 16, ay), (ax + 18, ay), color, 4, tipLength=0.45)
    elif label == "ON CENTER":
        cv2.arrowedLine(out, (ax, ay + 16), (ax, ay - 16), color, 4, tipLength=0.45)
    else:
        cv2.circle(out, (ax, ay), 8, color, 2, cv2.LINE_AA)

    cv2.putText(out, label, (x0 + 70, y0 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2, cv2.LINE_AA)
    cv2.putText(
        out,
        f"Rec. Wheel: {wheel_pct:.0f}%",
        (x0 + 70, y0 + 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def _draw_road_minimap(
    out: np.ndarray,
    lane: LaneDetectionResult,
    label: str,
    wheel_pct: float,
) -> None:
    """
    Draw a compact top-down 'Road Map' radar panel in the bottom-right corner
    showing the detected road corridor, sidelines, middle dashes, car pose,
    and active steering vector so tracking/corner errors are immediately visible.
    """
    h, w = out.shape[:2]
    map_size = max(116, min(170, int(round(h * 0.44))))
    mx0 = w - map_size - 10
    my0 = h - map_size - 10
    if mx0 < 10 or my0 < 40:
        return

    panel = np.full((map_size, map_size, 3), (18, 20, 24), dtype=np.uint8)
    cx = map_size // 2
    car_y = map_size - 22

    # Reference grid (center vertical guide + near/far distance rings)
    for gy in (int(map_size * 0.28), int(map_size * 0.56)):
        cv2.line(panel, (6, gy), (map_size - 6, gy), (42, 46, 52), 1)
    cv2.line(panel, (cx, 16), (cx, car_y), (55, 58, 66), 1, cv2.LINE_AA)

    y_top = h * 0.62
    y_bot = h * 0.96
    y_span = max(1.0, y_bot - y_top)

    def to_bev(pt: Tuple[int, int]) -> Tuple[int, int]:
        px, py = pt
        t = float(np.clip((py - y_top) / y_span, 0.0, 1.0))  # 0=far .. 1=near
        # Undo perspective foreshortening so road width looks roughly constant top-down
        persp_scale = 0.30 + 0.70 * t
        x_norm = ((px - w * 0.5) / (w * 0.5)) / persp_scale
        bx = int(np.clip(cx + x_norm * (map_size * 0.34), 4, map_size - 5))
        by = int(np.clip(18 + t * (car_y - 22), 18, car_y - 4))
        return (bx, by)

    # Shaded road corridor + left/right/center polylines
    if len(lane.left_points) >= 2 and len(lane.right_points) >= 2:
        l_bev = [to_bev(p) for p in lane.left_points]
        r_bev = [to_bev(p) for p in lane.right_points]
        poly = np.array(l_bev + list(reversed(r_bev)), dtype=np.int32)
        cv2.fillPoly(panel, [poly], (30, 85, 35))
        cv2.polylines(panel, [np.array(l_bev, dtype=np.int32).reshape((-1, 1, 2))], False, (255, 225, 0), 2, cv2.LINE_AA)
        cv2.polylines(panel, [np.array(r_bev, dtype=np.int32).reshape((-1, 1, 2))], False, (0, 145, 255), 2, cv2.LINE_AA)

    if len(lane.center_points) >= 2:
        c_bev = [to_bev(p) for p in lane.center_points]
        cv2.polylines(panel, [np.array(c_bev, dtype=np.int32).reshape((-1, 1, 2))], False, (0, 255, 255), 2, cv2.LINE_AA)

    for dp in lane.dash_points:
        cv2.circle(panel, to_bev(dp), 2, (0, 255, 255), -1, cv2.LINE_AA)

    # Steering vector arrow from the car nose
    steer_norm = (wheel_pct - 50.0) / 50.0
    ang = steer_norm * 0.85  # radians
    vec_len = int(map_size * 0.28)
    vx = int(cx + np.sin(ang) * vec_len)
    vy = int(car_y - np.cos(ang) * vec_len)
    vec_col = (0, 100, 255) if (label.startswith("LOCK") or label.startswith("HOLD")) else (0, 255, 120)
    cv2.arrowedLine(panel, (cx, car_y - 4), (vx, vy), vec_col, 2, cv2.LINE_AA, tipLength=0.32)

    # Car triangle at bottom-center
    car_tri = np.array([[cx, car_y - 9], [cx - 7, car_y + 5], [cx + 7, car_y + 5]], dtype=np.int32)
    cv2.fillPoly(panel, [car_tri], (240, 240, 240))

    # Compact header inside minimap
    state_tag = "LOCK" if label.startswith("LOCK") else ("HOLD" if label.startswith("HOLD") else "MAP")
    hdr_col = (0, 120, 255) if state_tag in ("LOCK", "HOLD") else (0, 255, 255)
    cv2.putText(panel, f"{state_tag} {lane.confidence*100:.0f}%", (5, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, hdr_col, 1, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (map_size - 1, map_size - 1), hdr_col, 1)

    # Blend slightly over the main video frame
    roi = out[my0 : my0 + map_size, mx0 : mx0 + map_size]
    cv2.addWeighted(panel, 0.84, roi, 0.16, 0.0, roi)


def _draw_road_detection(
    frame_bgr: np.ndarray,
    lane: LaneDetectionResult,
    mode_label: str = "MANUAL",
) -> np.ndarray:
    """Draw the detected road corridor, 2 limiting lines, partial middle line, turn banner, and top-down map."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    thick = max(2, int(round(w / 240.0)))

    # 1. Shaded drivable road corridor between Left and Right limiting lines
    if len(lane.left_points) >= 2 and len(lane.right_points) >= 2:
        poly_pts = np.array(
            lane.left_points + list(reversed(lane.right_points)),
            dtype=np.int32,
        )
        shade = out.copy()
        cv2.fillPoly(shade, [poly_pts], (40, 175, 40))
        cv2.addWeighted(shade, 0.28, out, 0.72, 0.0, out)

    # 2. Left limiting line (cyan) & Right limiting line (orange)
    if len(lane.left_points) >= 2:
        l_pts = np.array(lane.left_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [l_pts], False, (255, 225, 0), thick + 1, cv2.LINE_AA)
    if len(lane.right_points) >= 2:
        r_pts = np.array(lane.right_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [r_pts], False, (0, 145, 255), thick + 1, cv2.LINE_AA)

    # 3. Partial middle-dash hits + fitted smooth middle line (yellow)
    for dx, dy in lane.dash_points:
        cv2.circle(out, (dx, dy), max(3, thick), (0, 255, 255), -1, cv2.LINE_AA)
    if len(lane.center_points) >= 2:
        c_pts = np.array(lane.center_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [c_pts], False, (0, 255, 255), thick + 2, cv2.LINE_AA)

        # Car nose centerline crosshair & horizontal offset vector to the yellow middle line
        car_x = w // 2
        ref_y = int(round(h * 0.80))
        target_x = int(round(car_x + lane.near_error * (w * 0.5)))
        cv2.line(out, (car_x, ref_y - 12), (car_x, ref_y + 12), (255, 255, 255), 2, cv2.LINE_AA)
        if abs(target_x - car_x) > 4:
            cv2.arrowedLine(out, (car_x, ref_y), (target_x, ref_y), (0, 255, 255), 2, tipLength=0.35)

    # 4. Detection status header
    l_tag = "L" if lane.has_left else "-"
    c_tag = "C" if lane.has_center else "-"
    r_tag = "R" if lane.has_right else "-"
    status = f"Mode: {mode_label} | Lines: [{l_tag}|{c_tag}|{r_tag}] | Confidence: {lane.confidence*100:.0f}%"
    status_color = (0, 255, 0) if mode_label == "AUTO" else (0, 255, 255)
    cv2.putText(out, status, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, status, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, status_color, 2, cv2.LINE_AA)

    # 5. Top-center turn-direction recommendation banner + bottom-right top-down Road Map
    label, _, _, wheel_pct = _recommend_turn(lane)
    _draw_turn_banner(out, lane)
    _draw_road_minimap(out, lane, label, wheel_pct)
    return out


def _viewer_auto_command(lane: LaneDetectionResult, prev_wheel: float = 50.0) -> ControlCommand:
    """Turn the viewer's own middle-line advice into a smooth (wheel, speed) command."""
    label, _, _, rec_wheel = _recommend_turn(lane)
    if label.startswith("HOLD ") or label.startswith("LOCK "):
        # Insistent full-lock steering through sharp corners and brief occlusions
        return ControlCommand(wheel=rec_wheel, speed=45.0).clamped()

    # Smooth EMA steering (eliminates straightaway zigzagging)
    wheel = 0.30 * prev_wheel + 0.70 * rec_wheel
    steer_effort = abs(wheel - 50.0) / 50.0
    speed = 90.0 - 45.0 * min(1.0, steer_effort)
    return ControlCommand(wheel=wheel, speed=speed).clamped()


def main() -> None:
    parser = argparse.ArgumentParser(description="Passive Road-Detection Viewer (Simulator or Video)")
    parser.add_argument("--video", type=str, default=None, help="Path to any .mp4 video file (omit for simulator)")
    parser.add_argument("--width", type=int, default=960, help="Frame width in pixels (default: 960)")
    parser.add_argument(
        "--algo",
        type=str,
        choices=("lane", "deeppicar", "bc"),
        default="lane",
        help="Steering/detection algorithm: 'lane' (default), 'deeppicar', or 'bc' (Behavioral Cloning)",
    )
    args = parser.parse_args()

    is_video = args.video is not None
    if is_video:
        backend: CarBackend = VideoFileBackend(args.video, max_width=args.width)
        sim: SimulatorBackend | None = None
    else:
        sim = SimulatorBackend(render_width=args.width)
        backend = sim

    detector = LaneDetector()
    deeppicar = DeepPiCarFollower()
    bc_pilot = BehavioralCloningPilot()
    algo_cycle = ("lane", "deeppicar", "bc")
    algo = args.algo

    frame, tel = backend.reset()
    use_win_keys = sys.platform == "win32"
    speed = 0.0   # starts at 0%, tap W/S for +/-10% (identical to real car_control.py!)
    wheel = STRAIGHT_WHEEL
    auto_drive = False
    show_mask = True
    show_minimap = not is_video
    paused = False

    prev_keys: dict[int, bool] = {}

    def key_just_pressed(vk: int) -> bool:
        if not use_win_keys:
            return False
        down = _is_key_down_win(vk)
        was_down = prev_keys.get(vk, False)
        prev_keys[vk] = down
        return down and not was_down

    title_src = os.path.basename(args.video) if is_video else "Simulator"
    win_name = f"Ex4 Road Detection Viewer ({title_src})"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
    first_frame = True

    if is_video:
        print(f"Road Detection Viewer started on video: {args.video}")
    else:
        print("Road Detection Viewer started. Press [M] to toggle MANUAL (WASD) <-> AUTO (viewer drives).")

    try:
        while frame is not None:
            mode_label = "VIDEO" if is_video else ("AUTO" if auto_drive else "MANUAL")
            dp_res = None
            bc_res = None
            lane = None
            if algo == "deeppicar":
                dp_res = deeppicar.process(frame, return_mask=show_mask)
                vis = draw_deeppicar_overlay(frame, dp_res, mode_label=mode_label)
                active_mask = dp_res.line_mask
            elif algo == "bc":
                bc_res = bc_pilot.process(frame, return_mask=show_mask)
                vis = draw_bc_overlay(frame, bc_res, mode_label=mode_label, model_loaded=bc_pilot.is_loaded)
                active_mask = bc_res.line_mask
            else:
                lane = detector.detect(frame, return_mask=show_mask)
                vis = _draw_road_detection(frame, lane, mode_label=mode_label)
                active_mask = lane.white_mask

            if show_minimap and sim is not None:
                mini = sim.renderer.render_minimap(sim.state, width=220)
                mh, mw = mini.shape[:2]
                vis[10:10 + mh, vis.shape[1] - mw - 10:vis.shape[1] - 10] = mini

            # Footer legend bar
            h, w = vis.shape[:2]
            bar = np.full((30, w, 3), (28, 28, 32), dtype=np.uint8)
            algo_tag = algo.upper()
            if is_video:
                state_txt = "PAUSED" if paused else f"VIDEO t={tel.timestamp:4.1f}s"
                legend = (
                    f"{state_txt} | Algo:{algo_tag} | "
                    "[G] Switch Algo  [Space] Pause  [V] Mask  [R] Replay  [Q] Quit"
                )
            else:
                cms = sim.state.velocity_mm_s / 10.0
                legend = (
                    f"{mode_label} | {algo_tag} | Spd:{speed:.0f}% ({cms:.1f}cm/s Laps:{tel.lap_count} Off:{tel.out_of_lane_count}) | "
                    "[W/S]+-5% [A/D]Steer [M]Auto [G]Algo [V]Mask [R]Reset [Q]Quit"
                )
            cv2.putText(bar, legend, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)

            if show_mask and active_mask is not None:
                mask_bgr = cv2.cvtColor(active_mask, cv2.COLOR_GRAY2BGR)
                mask_resized = cv2.resize(mask_bgr, (w, int(h * 0.25)), interpolation=cv2.INTER_NEAREST)
                cv2.putText(
                    mask_resized,
                    "Line Contrast Mask (Color-Agnostic: Left + Right Constant Lines & Partial Middle Line)",
                    (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                display_img = np.vstack([vis, bar, mask_resized])
            else:
                display_img = np.vstack([vis, bar])

            cv2.imshow(win_name, display_img)
            if first_frame:
                cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 0)
                first_frame = False

            key = cv2.waitKey(int(1000 / backend.fps)) & 0xFF
            if use_win_keys:
                if key_just_pressed(ord("Q")) or key_just_pressed(0x1B):
                    break
                if key_just_pressed(ord("V")):
                    show_mask = not show_mask
                if key_just_pressed(ord("T")) and not is_video:
                    show_minimap = not show_minimap
                if key_just_pressed(0x20):
                    if is_video:
                        paused = not paused
                    else:
                        auto_drive = False
                        speed = 0.0
                if key_just_pressed(ord("G")):
                    algo = algo_cycle[(algo_cycle.index(algo) + 1) % len(algo_cycle)]
                    detector.reset()
                    deeppicar.reset()
                    bc_pilot.reset()
                    reset_turn_memory()
                    print(f"Algorithm -> {algo.upper()}")
                if key_just_pressed(ord("R")):
                    detector.reset()
                    deeppicar.reset()
                    bc_pilot.reset()
                    reset_turn_memory()
                    frame, tel = backend.reset()
                    wheel, speed = STRAIGHT_WHEEL, 0.0
                    paused = False
                    continue
                if not is_video:
                    if key_just_pressed(ord("M")):
                        auto_drive = not auto_drive
                        if auto_drive and speed <= 0.0:
                            speed = 70.0
                        print(f"Switched mode -> {'AUTO (viewer driving)' if auto_drive else 'MANUAL (WASD)'}")
                    if key_just_pressed(ord("W")) or key_just_pressed(0x26):
                        speed = min(100.0, speed + 5.0)
                        print(f"Speed -> {speed:.0f}%")
                    if key_just_pressed(ord("S")) or key_just_pressed(0x28):
                        speed = max(0.0, speed - 5.0)
                        print(f"Speed -> {speed:.0f}%")
            else:
                if key in (ord("q"), 27):
                    break
                elif key == ord("m") and not is_video:
                    auto_drive = not auto_drive
                    if auto_drive and speed <= 0.0:
                        speed = 70.0
                elif key == ord("v"):
                    show_mask = not show_mask
                elif key == ord("t") and not is_video:
                    show_minimap = not show_minimap
                elif key == ord(" "):
                    if is_video:
                        paused = not paused
                    else:
                        auto_drive = False
                        speed = 0.0
                elif key in (ord("w"), ord("W")) and not is_video:
                    speed = min(100.0, speed + 5.0)
                elif key in (ord("s"), ord("S")) and not is_video:
                    speed = max(0.0, speed - 5.0)
                elif key == ord("g"):
                    algo = algo_cycle[(algo_cycle.index(algo) + 1) % len(algo_cycle)]
                    detector.reset()
                    deeppicar.reset()
                    bc_pilot.reset()
                    reset_turn_memory()
                    print(f"Algorithm -> {algo.upper()}")
                elif key == ord("r"):
                    detector.reset()
                    deeppicar.reset()
                    bc_pilot.reset()
                    reset_turn_memory()
                    frame, tel = backend.reset()
                    wheel, speed = STRAIGHT_WHEEL, 0.0
                    paused = False
                    continue

            if is_video:
                if not paused:
                    frame, tel = backend.get_frame()
                continue

            if auto_drive:
                if algo == "deeppicar" and dp_res is not None:
                    steer_effort = abs(dp_res.wheel_pct - 50.0) / 50.0
                    dp_spd = 90.0 - 45.0 * min(1.0, steer_effort)
                    cmd = ControlCommand(
                        wheel=dp_res.wheel_pct,
                        speed=min(dp_spd, speed) if speed > 0.0 else 0.0,
                    ).clamped()
                elif algo == "bc" and bc_res is not None:
                    steer_effort = abs(bc_res.wheel_pct - 50.0) / 50.0
                    bc_spd = 90.0 - 35.0 * min(1.0, steer_effort)
                    cmd = ControlCommand(
                        wheel=bc_res.wheel_pct,
                        speed=min(bc_spd, speed) if speed > 0.0 else 0.0,
                    ).clamped()
                else:
                    cmd = _viewer_auto_command(lane, prev_wheel=wheel)
                    cmd = ControlCommand(wheel=cmd.wheel, speed=min(cmd.speed, speed) if speed > 0.0 else 0.0)
                wheel = cmd.wheel
                frame, tel = backend.step(cmd)
                continue

            if use_win_keys:
                left_held = _is_key_down_win(ord("A")) or _is_key_down_win(0x25)
                right_held = _is_key_down_win(ord("D")) or _is_key_down_win(0x27)
                if left_held and not right_held:
                    wheel = LEFT_TURN_WHEEL
                elif right_held and not left_held:
                    wheel = RIGHT_TURN_WHEEL
                else:
                    wheel = STRAIGHT_WHEEL

            frame, tel = backend.step(ControlCommand(wheel=wheel, speed=speed))
    finally:
        cv2.destroyAllWindows()
        backend.close()


if __name__ == "__main__":
    main()
