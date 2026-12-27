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
from typing import Optional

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


# Remembers the last non-zero turn direction so losing the road mid-turn
# holds the turn cleanly without using any stale road cache.
_LAST_TURN_MEM: tuple[str, int, tuple[int, int, int], float] = ("HARD RIGHT", 2, (0, 140, 255), 100.0)


def reset_turn_memory() -> None:
    global _LAST_TURN_MEM
    _LAST_TURN_MEM = ("HARD RIGHT", 2, (0, 140, 255), 100.0)


def _recommend_turn(lane: LaneDetectionResult) -> tuple[str, int, tuple[int, int, int], float]:
    """
    Clean, continuous proportional Pure-Pursuit steering (matching our best 1m58s run):
    - Zero road-cache lag (always 100% live frame when road is visible).
    - Smooth continuous wheel_pct (no bang-bang cliffs that cause zigzagging!).
    - Holds last non-zero turn only when road is lost (Confidence < 0.18).
    """
    global _LAST_TURN_MEM

    if lane.confidence < 0.18 or len(lane.center_points) < 2:
        prev_label, prev_dir, _, _ = _LAST_TURN_MEM
        # Always hold FULL mechanical lock (0% or 100%) when vision drops mid-turn!
        hold_wheel = 0.0 if prev_dir < 0 else 100.0
        return f"HOLD {prev_label}", prev_dir, (0, 140, 255), hold_wheel

    # Critically-damped middle-line centering + heading alignment:
    # - `0.45 * near_error` gently pulls the car to the middle line (never parks on the right edge!)
    # - `0.65 * road_dir` aligns heading with the road so it merges smoothly without zigzagging
    # - In genuine corners (|far_error| >= 0.26), full Pure-Pursuit steers decisively into the turn
    road_dir = lane.far_error - lane.near_error
    if abs(lane.far_error) >= 0.26:
        score = 0.78 * lane.far_error + 0.22 * lane.near_error
    else:
        score = 0.65 * road_dir + 0.45 * lane.near_error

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
    return res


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


def _draw_road_detection(
    frame_bgr: np.ndarray,
    lane: LaneDetectionResult,
    mode_label: str = "MANUAL",
) -> np.ndarray:
    """Draw the detected road corridor, 2 limiting lines, partial middle line, and turn banner."""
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

    # 5. Top-center turn-direction recommendation banner
    _draw_turn_banner(out, lane)
    return out


def _viewer_auto_command(lane: LaneDetectionResult, prev_wheel: float = 50.0) -> ControlCommand:
    """Turn the viewer's own middle-line advice into a smooth (wheel, speed) command."""
    label, _, _, rec_wheel = _recommend_turn(lane)
    if label.startswith("HOLD "):
        return ControlCommand(wheel=rec_wheel, speed=40.0).clamped()

    # Smooth EMA steering (matching our best 1m58s run — eliminates zigzagging!)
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
                    "[W/S]+-10% [A/D]Steer [M]Auto [G]Algo [V]Mask [R]Reset [Q]Quit"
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
                        speed = min(100.0, speed + 10.0)
                        print(f"Speed -> {speed:.0f}%")
                    if key_just_pressed(ord("S")) or key_just_pressed(0x28):
                        speed = max(0.0, speed - 10.0)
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
                    speed = min(100.0, speed + 10.0)
                elif key in (ord("s"), ord("S")) and not is_video:
                    speed = max(0.0, speed - 10.0)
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
