"""
Ex4 Road Detection & Autonomous Control App (`road_app.py`).

Decoupled desktop app that receives raw FPV frames from ANY `CarBackend`
(Simulator, Real `.mp4` video, or Live RC Car) and detects the road ahead
using:
  - Left limiting line  (cyan)
  - Right limiting line (orange)
  - Partial middle line (yellow dots + fused yellow centerline)
  - Shaded drivable road corridor (semi-transparent green)

Interactive hotkeys:
  M         : Toggle AUTO (AI drives) vs MANUAL (WASD fixed turn rate)
  V         : Toggle live white-line mask debug panel
  R         : Reset simulator to start/finish line
  Q / Esc   : Quit

Run:
    python road_app.py                              # Live simulator (AUTO mode)
    python road_app.py --manual                     # Live simulator (MANUAL WASD + road detector)
    python road_app.py --video "2026110811243200 (1).mp4"   # Run on a real FPV video
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from controller.lane_detector import LaneDetector
from controller.overlay import draw_overlay
from controller.pid_controller import PIDSpeedController
from controller.video_backend import VideoFileBackend
from shared.interfaces import CarBackend, ControlCommand
from shared.logger import RunLogger
from simulator.sim_backend import SimulatorBackend


LEFT_TURN_WHEEL = 15.0
RIGHT_TURN_WHEEL = 85.0
STRAIGHT_WHEEL = 50.0


def _is_key_down_win(vk_code: int) -> bool:
    import ctypes
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


def _compose_debug_panel(overlay: np.ndarray, white_mask: np.ndarray | None, mode_str: str, fps_val: float) -> np.ndarray:
    """Attach the live binary white-line mask below the main view when debug view is enabled."""
    h, w = overlay.shape[:2]
    bar = np.zeros((34, w, 3), dtype=np.uint8)
    bar[:] = (28, 28, 32)
    legend = (
        f"Mode: {mode_str}  |  FPS: {fps_val:4.1f}  |  "
        "Cyan=Left  Orange=Right  Yellow=Middle  |  [M] Mode  [V] Mask  [R] Reset  [Q] Quit"
    )
    cv2.putText(bar, legend, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

    if white_mask is None:
        return np.vstack([overlay, bar])

    mask_bgr = cv2.cvtColor(white_mask, cv2.COLOR_GRAY2BGR)
    mask_h = int(h * 0.28)
    mask_resized = cv2.resize(mask_bgr, (w, mask_h), interpolation=cv2.INTER_NEAREST)
    cv2.putText(
        mask_resized,
        "White-Line Mask (2 Limiting Lines + Partial Middle Line)",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([overlay, bar, mask_resized])


def main() -> None:
    parser = argparse.ArgumentParser(description="Ex4 Road Detection & Autonomous Control App")
    parser.add_argument("--video", type=str, default=None, help="Run on a real .mp4 recording instead of simulator")
    parser.add_argument("--width", type=int, default=960, help="Frame width in pixels (default: 960)")
    parser.add_argument("--manual", action="store_true", help="Start in MANUAL (WASD) mode instead of AUTO")
    parser.add_argument("--record", action="store_true", help="Save raw.mp4, overlay.mp4, and commands.csv to logs/")
    args = parser.parse_args()

    is_video = args.video is not None
    if is_video:
        backend: CarBackend = VideoFileBackend(args.video, max_width=args.width)
        auto_mode = True
    else:
        backend = SimulatorBackend(render_width=args.width)
        auto_mode = not args.manual

    detector = LaneDetector()
    controller = PIDSpeedController()
    logger = RunLogger(
        base_dir="logs",
        run_name="road_app",
        fps=backend.fps,
        frame_size=backend.frame_size,
        enabled=args.record,
    )

    frame, tel = backend.reset()
    dt = 1.0 / max(1.0, backend.fps)
    show_mask = True
    manual_speed = 70.0
    use_win_keys = sys.platform == "win32"

    win_name = "Ex4 Road Detection App"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
    first_frame = True

    fps_smooth = backend.fps
    t_prev = time.perf_counter()

    try:
        while frame is not None:
            # 1. Detect the 2 limiting lines + partial middle line from raw frame ONLY
            lane = detector.detect(frame, return_mask=show_mask)
            auto_cmd = controller.compute(lane, dt=dt)

            # 2. Choose command (AUTO from detector, or MANUAL WASD for interactive testing)
            if auto_mode or is_video:
                cmd = auto_cmd
                mode_str = "VIDEO" if is_video else "AUTO"
            else:
                mode_str = "MANUAL"
                wheel = STRAIGHT_WHEEL
                if use_win_keys:
                    left_held = _is_key_down_win(ord("A")) or _is_key_down_win(0x25)
                    right_held = _is_key_down_win(ord("D")) or _is_key_down_win(0x27)
                    up_held = _is_key_down_win(ord("W")) or _is_key_down_win(0x26)
                    down_held = _is_key_down_win(ord("S")) or _is_key_down_win(0x28)
                    if _is_key_down_win(0x20):
                        manual_speed = 0.0
                    elif up_held:
                        manual_speed = min(100.0, manual_speed + 4.0)
                    elif down_held:
                        manual_speed = max(0.0, manual_speed - 5.0)
                    if left_held and not right_held:
                        wheel = LEFT_TURN_WHEEL
                    elif right_held and not left_held:
                        wheel = RIGHT_TURN_WHEEL
                cmd = ControlCommand(wheel=wheel, speed=manual_speed)

            # 3. Render overlay (corridor + 2 limiting lines + yellow middle line + green Wheel/Speed)
            overlay = draw_overlay(frame, lane, cmd, telemetry=tel, show_corridor=True)
            logger.log(tel.frame_index, frame, overlay, cmd, timestamp=tel.timestamp)

            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-4, now - t_prev)
            t_prev = now
            fps_smooth = 0.85 * fps_smooth + 0.15 * inst_fps

            display_img = _compose_debug_panel(
                overlay,
                lane.white_mask if show_mask else None,
                mode_str=mode_str,
                fps_val=fps_smooth,
            )
            cv2.imshow(win_name, display_img)
            if first_frame:
                cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 0)
                first_frame = False

            key = cv2.waitKey(int(1000 / backend.fps)) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m") and not is_video:
                auto_mode = not auto_mode
                controller.reset()
            elif key == ord("v"):
                show_mask = not show_mask
            elif key == ord("r"):
                controller.reset()
                frame, tel = backend.reset()
                continue

            frame, tel = backend.step(cmd)
    finally:
        logger.close()
        cv2.destroyAllWindows()
        backend.close()


if __name__ == "__main__":
    main()
