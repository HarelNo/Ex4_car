"""
Real Wi-Fi RC Car Control App (`car_control.py`).

Lets you drive your physical Wi-Fi FPV car (172.16.11.1, UDP 23458 + RTSP)
from your PC with the EXACT same feel as the simulator, plus instant switching
between MANUAL and AUTO (road-following) mode!

Controls:
  W (tap)        : Increase speed by +5% (0% -> 100%)
  S (tap)        : Decrease speed by -5% (100% -> 0%)
  Hold A / D     : Fixed full-lock LEFT / RIGHT turn while held (snaps straight on release)
  Space          : Emergency STOP (sets speed to 0% & exits AUTO mode)
  M              : Toggle MANUAL (WASD) <-> AUTO (road detector drives the real car!)
  I              : Invert left/right steering if your car's servo is reversed
  O              : Toggle Road Detection + Turn Recommendation overlay
  V              : Toggle color-agnostic line-contrast debug mask
  R              : Start / Stop recording (raw.mp4 + overlay.mp4 + commands.csv in logs/)
  Q / Esc        : Safe STOP + Center + Quit

Run:
    python car_control.py
    python car_control.py --tcp           # Use TCP RTSP if UDP shows artifacts
    python car_control.py --invert-steer  # Start with left/right steering inverted
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from controller.bc_pilot import BehavioralCloningPilot, draw_bc_overlay
from controller.deeppicar_follower import DeepPiCarFollower, draw_deeppicar_overlay
from controller.lane_detector import LaneDetector
from controller.wifi_backend import (
    CENTER_BYTE,
    DEFAULT_CAR_IP,
    DEFAULT_CAR_RTSP_URL,
    DEFAULT_CONTROL_PORT,
    THROTTLE_REV_BYTE,
    THROTTLE_STOP_BYTE,
    WiFiCameraBackend,
)
from road_viewer import _draw_road_detection, _viewer_auto_command, reset_turn_memory
from shared.interfaces import ControlCommand
from shared.logger import RunLogger


LEFT_TURN_WHEEL = 0.0
RIGHT_TURN_WHEEL = 100.0
STRAIGHT_WHEEL = 50.0


def _is_key_down_win(vk_code: int) -> bool:
    import ctypes
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Wi-Fi RC Car Control App (Simulator-style WASD + AUTO)")
    parser.add_argument("--ip", type=str, default=DEFAULT_CAR_IP, help="Car IP address (default: 172.16.11.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_CONTROL_PORT, help="UDP control port (default: 23458)")
    parser.add_argument("--url", type=str, default=DEFAULT_CAR_RTSP_URL, help="RTSP camera URL")
    parser.add_argument("--width", type=int, default=640, help="Display width (default: 640 for lowest latency)")
    parser.add_argument("--udp", action="store_true", help="Use UDP RTSP transport (default: TCP/PyAV zero-cutout)")
    parser.add_argument("--invert-steer", action="store_true", help="Invert left/right steering direction")
    parser.add_argument("--trim", type=float, default=-8.5, help="Steering center trim in wheel%% (default: -8.5)")
    parser.add_argument(
        "--algo",
        type=str,
        choices=("lane", "deeppicar", "bc"),
        default="bc",
        help="Steering/detection algorithm: 'bc' (Behavioral Cloning, default), 'lane', or 'deeppicar'",
    )
    args = parser.parse_args()

    print(f"Connecting to Wi-Fi RC Car ({args.ip}:{args.port} UDP | {args.url}) ...")
    backend = WiFiCameraBackend(
        url=args.url,
        car_ip=args.ip,
        control_port=args.port,
        max_width=args.width,
        use_tcp=not args.udp,
        enable_motors=True,
        invert_steering=args.invert_steer,
        steering_trim_pct=args.trim,
    )
    print(f"Connected via {backend.active_transport}! Ready to drive.")
    print("Tap W/S for +/-5% speed (0%-100%), Hold A/D to steer, Space for STOP, M for AUTO/MANUAL, Q to quit.")

    detector = LaneDetector()
    deeppicar = DeepPiCarFollower()
    bc_pilot = BehavioralCloningPilot()
    algo_cycle = ("bc", "lane", "deeppicar")
    algo = args.algo
    use_win_keys = sys.platform == "win32"

    auto_drive = False
    pulse_corners = False  # Smooth continuous slowdown in turns (press P to toggle pulse mode)
    show_overlay = True
    show_mask = True
    target_speed = 0.0   # starts safely at 0%; tap W/S to step by 10% (0%..100%)
    wheel = STRAIGHT_WHEEL

    # Auto-record every run (raw.mp4, overlay.mp4, commands.csv) right from startup!
    logger: RunLogger | None = RunLogger(
        base_dir="logs",
        run_name="real_car",
        fps=backend.fps,
        frame_size=backend.frame_size,
        enabled=True,
    )
    print(f"Auto-recording active -> {logger.run_dir}")

    # Track previous key states for layout-independent rising-edge detection on Windows
    prev_keys: dict[int, bool] = {}

    def key_just_pressed(vk: int) -> bool:
        if not use_win_keys:
            return False
        down = _is_key_down_win(vk)
        was_down = prev_keys.get(vk, False)
        prev_keys[vk] = down
        return down and not was_down

    win_name = f"Ex4 Real Wi-Fi Car Control ({backend.active_transport})"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
    first_frame = True

    fps_smooth = backend.fps
    t_prev = time.perf_counter()

    try:
        while True:
            backend.wait_for_frame(timeout_s=0.05)
            frame, tel = backend.get_frame()
            if frame is None:
                continue

            # 1. Road detection (runs whenever overlay or AUTO is active)
            dp_res = None
            bc_res = None
            lane = None
            active_mask = None
            if show_overlay or auto_drive:
                if algo == "deeppicar":
                    dp_res = deeppicar.process(frame, return_mask=show_mask)
                    active_mask = dp_res.line_mask
                elif algo == "bc":
                    bc_res = bc_pilot.process(frame, return_mask=show_mask)
                    active_mask = bc_res.line_mask
                else:
                    lane = detector.detect(frame, return_mask=show_mask)
                    active_mask = lane.white_mask

            # 2. Compute & send motor command
            if auto_drive and (lane is not None or dp_res is not None or bc_res is not None):
                if algo == "deeppicar" and dp_res is not None:
                    cmd_wheel = dp_res.wheel_pct
                    is_hard_turn = (abs(cmd_wheel - 50.0) >= 35.0) or (len(dp_res.lane_lines) == 0)
                elif algo == "bc" and bc_res is not None:
                    cmd_wheel = bc_res.wheel_pct
                    is_hard_turn = abs(cmd_wheel - 50.0) >= 35.0
                else:
                    raw_cmd = _viewer_auto_command(lane, prev_wheel=wheel)
                    cmd_wheel = raw_cmd.wheel
                    is_hard_turn = (abs(cmd_wheel - 50.0) >= 35.0) or (lane.confidence < 0.20)

                if target_speed <= 0.0:
                    auto_spd = 0.0
                elif pulse_corners and is_hard_turn:
                    phase = time.perf_counter() % 0.30
                    auto_spd = target_speed if phase < 0.16 else 0.0
                elif is_hard_turn:
                    auto_spd = max(10.0, target_speed * 0.85)
                else:
                    auto_spd = target_speed

                cmd = ControlCommand(wheel=cmd_wheel, speed=auto_spd)
                wheel = cmd.wheel
                backend.send_command(cmd)
            else:
                # Manual driving: hold A/D for fixed full-lock steering, W/S steps speed by 10%
                if use_win_keys:
                    left_held = _is_key_down_win(ord("A")) or _is_key_down_win(0x25)
                    right_held = _is_key_down_win(ord("D")) or _is_key_down_win(0x27)
                    if left_held and not right_held:
                        wheel = LEFT_TURN_WHEEL
                    elif right_held and not left_held:
                        wheel = RIGHT_TURN_WHEEL
                    else:
                        wheel = STRAIGHT_WHEEL

                cmd = ControlCommand(wheel=wheel, speed=target_speed)
                backend.send_command(cmd)

            # 3. Render display
            mode_label = "AUTO" if auto_drive else "MANUAL"
            if show_overlay and algo == "deeppicar" and dp_res is not None:
                vis = draw_deeppicar_overlay(frame, dp_res, mode_label=mode_label)
            elif show_overlay and algo == "bc" and bc_res is not None:
                vis = draw_bc_overlay(frame, bc_res, mode_label=mode_label, model_loaded=bc_pilot.is_loaded)
            elif show_overlay and lane is not None:
                vis = _draw_road_detection(frame, lane, mode_label=mode_label)
            else:
                vis = frame.copy()

            if logger is not None:
                logger.log(tel.frame_index, frame, vis, cmd, timestamp=tel.timestamp)

            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-4, now - t_prev)
            t_prev = now
            fps_smooth = 0.85 * fps_smooth + 0.15 * inst_fps

            h, w = vis.shape[:2]
            st_b, th_b = backend.raw_state
            if logger is not None:
                cv2.circle(vis, (w - 24, 24), 8, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(vis, "REC", (w - 78, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)

            bar = np.full((34, w, 3), (28, 28, 32), dtype=np.uint8)
            algo_tag = algo.upper()
            pls_txt = "ON" if pulse_corners else "OFF"
            legend = (
                f"{mode_label} | {algo_tag} | Spd:{target_speed:.0f}% | Trim:{backend.steering_trim_pct:+.1f}% | {fps_smooth:4.1f}FPS | "
                "[M]Auto [G]Algo [ / ]Trim [Q]Quit"
            )
            cv2.putText(bar, legend, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

            if show_mask and active_mask is not None:
                mask_bgr = cv2.cvtColor(active_mask, cv2.COLOR_GRAY2BGR)
                mask_resized = cv2.resize(mask_bgr, (w, int(h * 0.25)), interpolation=cv2.INTER_NEAREST)
                display_img = np.vstack([vis, bar, mask_resized])
            else:
                display_img = np.vstack([vis, bar])

            cv2.imshow(win_name, display_img)
            if first_frame:
                cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 0)
                first_frame = False

            key = cv2.waitKey(1) & 0xFF
            if use_win_keys:
                if key_just_pressed(ord("Q")) or key_just_pressed(0x1B):
                    break
                if key_just_pressed(0x20):
                    auto_drive = False
                    target_speed = 0.0
                    backend.send_command(ControlCommand(wheel=50.0, speed=0.0))
                if key_just_pressed(ord("W")) or key_just_pressed(0x26):
                    target_speed = min(100.0, target_speed + 5.0)
                    print(f"Speed -> {target_speed:.0f}%")
                if key_just_pressed(ord("S")) or key_just_pressed(0x28):
                    target_speed = max(0.0, target_speed - 5.0)
                    print(f"Speed -> {target_speed:.0f}%")
                if key_just_pressed(ord("M")):
                    auto_drive = not auto_drive
                    detector.reset()
                    deeppicar.reset()
                    bc_pilot.reset()
                    reset_turn_memory()
                    print(f"Mode -> {'AUTO (road detector driving)' if auto_drive else 'MANUAL (WASD)'}")
                if key_just_pressed(ord("G")):
                    algo = algo_cycle[(algo_cycle.index(algo) + 1) % len(algo_cycle)]
                    detector.reset()
                    deeppicar.reset()
                    bc_pilot.reset()
                    reset_turn_memory()
                    print(f"Algorithm -> {algo.upper()}")
                if key_just_pressed(ord("I")):
                    backend.invert_steering = not backend.invert_steering
                    print(f"Steering invert -> {backend.invert_steering}")
                if key_just_pressed(ord("P")):
                    pulse_corners = not pulse_corners
                    print(f"Corner pulse-throttle -> {'ON' if pulse_corners else 'OFF'}")
                if key_just_pressed(0xDB):  # '[' key: steering center trim LEFT (-2%)
                    tr = backend.adjust_steering_trim_pct(-2.0)
                    print(f"Steering center trim -> {tr:+.1f}%")
                if key_just_pressed(0xDD):  # ']' key: steering center trim RIGHT (+2%)
                    tr = backend.adjust_steering_trim_pct(+2.0)
                    print(f"Steering center trim -> {tr:+.1f}%")
                if key_just_pressed(ord("O")):
                    show_overlay = not show_overlay
                if key_just_pressed(ord("V")):
                    show_mask = not show_mask
                if key_just_pressed(ord("R")):
                    if logger is None:
                        logger = RunLogger(
                            base_dir="logs",
                            run_name="real_car",
                            fps=backend.fps,
                            frame_size=backend.frame_size,
                            enabled=True,
                        )
                        print(f"Recording started -> {logger.run_dir}")
                    else:
                        print(f"Recording saved -> {logger.run_dir}")
                        logger.close()
                        logger = None
            else:
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    auto_drive = False
                    target_speed = 0.0
                    backend.send_command(ControlCommand(wheel=50.0, speed=0.0))
                elif key in (ord("w"), ord("W")):
                    target_speed = min(100.0, target_speed + 5.0)
                elif key in (ord("s"), ord("S")):
                    target_speed = max(0.0, target_speed - 5.0)
                elif key == ord("m"):
                    auto_drive = not auto_drive
                    detector.reset()
                    deeppicar.reset()
                    bc_pilot.reset()
                elif key == ord("g"):
                    algo = algo_cycle[(algo_cycle.index(algo) + 1) % len(algo_cycle)]
                    detector.reset()
                    deeppicar.reset()
                    bc_pilot.reset()
                    print(f"Algorithm -> {algo.upper()}")
    finally:
        if logger is not None:
            print(f"Recording saved -> {logger.run_dir}")
            logger.close()
        cv2.destroyAllWindows()
        backend.close()


if __name__ == "__main__":
    main()
