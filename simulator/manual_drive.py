"""
Interactive keyboard test drive for the standalone FPV Simulator.

Controls (real-time key-held detection on Windows — zero repeat lag!):
  A / Left  : Fixed constant-rate LEFT turn while held (instant straight on release)
  D / Right : Fixed constant-rate RIGHT turn while held (instant straight on release)
  W / Up    : Accelerate (up to 3.0 km/h max)
  S / Down  : Slow down / brake
  Space     : Instant stop
  R         : Reset car to start/finish line
  Q / Esc   : Quit

Run:
    python -m simulator.manual_drive
"""

from __future__ import annotations

import sys

import cv2

from shared.interfaces import ControlCommand
from simulator.sim_backend import SimulatorBackend


# Fixed steering command when holding A or D (constant turn rate, not gradual!)
LEFT_TURN_WHEEL = 15.0
RIGHT_TURN_WHEEL = 85.0
STRAIGHT_WHEEL = 50.0


def _is_key_down_win(vk_code: int) -> bool:
    import ctypes
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


def main() -> None:
    sim = SimulatorBackend(render_width=960)
    frame, tel = sim.reset()

    use_win_keys = sys.platform == "win32"
    speed = 70.0  # start at 70% (~5.8 cm/s) so you can drive smoothly right away
    wheel = STRAIGHT_WHEEL

    print("Manual Simulator Drive started (1.0m x 0.70m mat, max 0.60 km/h / 16.7 cm/s).")
    print("Hold A/D for fixed turn rate, W/S for speed, Space to stop, R to reset, Q to quit.")

    win_name = "Ex4 FPV Simulator (Manual Drive)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 960, 540)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
    first_frame = True

    while True:
        vis = frame.copy()
        mini = sim.renderer.render_minimap(sim.state, width=260)
        mh, mw = mini.shape[:2]
        vis[12:12 + mh, vis.shape[1] - mw - 12:vis.shape[1] - 12] = mini

        status_color = (0, 0, 255) if tel.out_of_lane else (0, 255, 0)
        kmh = sim.state.speed_kmh
        cms = sim.state.velocity_mm_s / 10.0
        cv2.putText(
            vis,
            f"Wheel: {wheel:.0f}%  Speed: {speed:.0f}% ({cms:.1f} cm/s | {kmh:.2f}/0.60 km/h)",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"Mat: 1.0m x 0.70m | Laps: {tel.lap_count} | Progress: {tel.lap_progress*100:.0f}% | Off-lane: {tel.out_of_lane_count}",
            (16, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            status_color,
            2,
            cv2.LINE_AA,
        )
        if tel.out_of_lane:
            cv2.putText(
                vis,
                "OUT OF LANE!",
                (16, 102),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow(win_name, vis)
        if first_frame:
            cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 0)
            first_frame = False
        key = cv2.waitKey(int(1000 / sim.fps)) & 0xFF

        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            frame, tel = sim.reset()
            wheel, speed = STRAIGHT_WHEEL, 70.0
            continue

        if use_win_keys:
            # Real-time key state: A/D set an exact constant turn rate while held
            left_held = _is_key_down_win(ord("A")) or _is_key_down_win(0x25)   # A or Left arrow
            right_held = _is_key_down_win(ord("D")) or _is_key_down_win(0x27)  # D or Right arrow
            up_held = _is_key_down_win(ord("W")) or _is_key_down_win(0x26)     # W or Up arrow
            down_held = _is_key_down_win(ord("S")) or _is_key_down_win(0x28)   # S or Down arrow
            space_held = _is_key_down_win(0x20)                                # Space

            if left_held and not right_held:
                wheel = LEFT_TURN_WHEEL
            elif right_held and not left_held:
                wheel = RIGHT_TURN_WHEEL
            else:
                wheel = STRAIGHT_WHEEL

            if space_held:
                speed = 0.0
            elif up_held:
                speed = min(100.0, speed + 4.0)
            elif down_held:
                speed = max(0.0, speed - 5.0)
        else:
            if key == ord(" "):
                speed = 0.0
                wheel = STRAIGHT_WHEEL
            elif key == ord("w"):
                speed = min(100.0, speed + 10.0)
                wheel = STRAIGHT_WHEEL
            elif key == ord("s"):
                speed = max(0.0, speed - 10.0)
                wheel = STRAIGHT_WHEEL
            elif key == ord("a"):
                wheel = LEFT_TURN_WHEEL
            elif key == ord("d"):
                wheel = RIGHT_TURN_WHEEL
            else:
                wheel = STRAIGHT_WHEEL

        frame, tel = sim.step(ControlCommand(wheel=wheel, speed=speed))

    cv2.destroyAllWindows()
    sim.close()


if __name__ == "__main__":
    main()
