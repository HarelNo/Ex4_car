"""
Ultra-Low-Latency Live Wi-Fi FPV Car Streamer (`wifi_stream.py`).

Streams live video from the connected Wi-Fi RC car directly into a desktop
window with minimal latency (UDP transport + zero-buffer FFmpeg + event-driven
frame wakeups).

Hotkeys:
  D       : Toggle live Road Detection + Turn Recommendation overlay
  V       : Toggle line-contrast debug mask (when Detection is ON)
  R       : Start / Stop recording raw `.mp4` to `recordings/`
  S       : Save a single `.jpg` snapshot to `recordings/`
  Q / Esc : Quit

Run:
    python wifi_stream.py                     # Ultra-low-latency UDP (auto-falls back to TCP)
    python wifi_stream.py --tcp               # Force TCP transport if UDP has artifacts
    python wifi_stream.py --detect            # Start with road detection overlay ON
    python wifi_stream.py --width 640         # Lower resolution for even faster processing
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime

import cv2
import numpy as np

from controller.lane_detector import LaneDetector
from controller.wifi_backend import DEFAULT_CAR_RTSP_URL, WiFiCameraBackend
from road_viewer import _draw_road_detection


def main() -> None:
    parser = argparse.ArgumentParser(description="Ultra-Low-Latency Wi-Fi RC Car Camera Streamer")
    parser.add_argument("--url", type=str, default=DEFAULT_CAR_RTSP_URL, help="RTSP/HTTP stream URL")
    parser.add_argument("--width", type=int, default=640, help="Display width in pixels (default: 640 for min latency)")
    parser.add_argument("--tcp", action="store_true", help="Force TCP RTSP transport (default: UDP for lowest latency)")
    parser.add_argument("--detect", action="store_true", help="Start with road detection overlay enabled")
    args = parser.parse_args()

    print(f"Connecting to Wi-Fi car camera at {args.url} ({'TCP' if args.tcp else 'UDP low-latency'}) ...")
    backend = WiFiCameraBackend(url=args.url, max_width=args.width, use_tcp=args.tcp, enable_motors=False)
    print(
        f"Connected via {backend.active_transport}! "
        f"Streaming at {backend.frame_size[0]}x{backend.frame_size[1]} (~{backend.fps:.1f} fps)."
    )

    detector = LaneDetector()
    detect_on = args.detect
    show_mask = False

    os.makedirs("recordings", exist_ok=True)
    writer: cv2.VideoWriter | None = None
    rec_path: str | None = None

    win_name = f"Ex4 Wi-Fi RC Car Live Stream ({backend.active_transport} Low-Latency)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
    first_frame = True

    fps_smooth = backend.fps
    t_prev = time.perf_counter()

    try:
        while True:
            # Wake up the instant a fresh frame is decoded (no fixed 15 ms polling delay)
            backend.wait_for_frame(timeout_s=0.05)
            frame, tel = backend.get_frame()
            if frame is None:
                continue

            if writer is not None:
                writer.write(frame)

            if detect_on:
                lane = detector.detect(frame, return_mask=show_mask)
                vis = _draw_road_detection(frame, lane, mode_label="LIVE WIFI")
                mask_img = lane.white_mask if show_mask else None
            else:
                vis = frame.copy()
                mask_img = None

            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-4, now - t_prev)
            t_prev = now
            fps_smooth = 0.85 * fps_smooth + 0.15 * inst_fps

            h, w = vis.shape[:2]
            if writer is not None:
                cv2.circle(vis, (w - 28, 26), 9, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(vis, "REC", (w - 86, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

            bar = np.full((30, w, 3), (28, 28, 32), dtype=np.uint8)
            det_txt = "ON" if detect_on else "OFF"
            rec_txt = "REC" if writer is not None else "IDLE"
            legend = (
                f"{backend.active_transport} ({w}x{h} | {fps_smooth:4.1f} FPS) | Det:{det_txt} | {rec_txt} | "
                "[D] Detect [V] Mask [R] Rec [S] Snap [Q] Quit"
            )
            cv2.putText(bar, legend, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)

            if mask_img is not None:
                mask_bgr = cv2.cvtColor(mask_img, cv2.COLOR_GRAY2BGR)
                mask_resized = cv2.resize(mask_bgr, (w, int(h * 0.25)), interpolation=cv2.INTER_NEAREST)
                display_img = np.vstack([vis, bar, mask_resized])
            else:
                display_img = np.vstack([vis, bar])

            cv2.imshow(win_name, display_img)
            if first_frame:
                cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 0)
                first_frame = False

            # 1 ms waitKey keeps UI responsive with zero artificial display lag
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("d"):
                detect_on = not detect_on
                detector.reset()
            elif key == ord("v"):
                show_mask = not show_mask
            elif key == ord("s"):
                snap = os.path.join("recordings", f"snap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                cv2.imwrite(snap, frame)
                print(f"Saved snapshot -> {snap}")
            elif key == ord("r"):
                if writer is None:
                    rec_path = os.path.join("recordings", f"wifi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(rec_path, fourcc, max(15.0, min(30.0, fps_smooth)), (w, h))
                    print(f"Recording started -> {rec_path}")
                else:
                    writer.release()
                    writer = None
                    print(f"Recording saved -> {rec_path}")
    finally:
        if writer is not None:
            writer.release()
            print(f"Recording saved -> {rec_path}")
        cv2.destroyAllWindows()
        backend.close()


if __name__ == "__main__":
    main()
