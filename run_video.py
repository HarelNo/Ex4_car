"""
Entry point: Run the exact same standalone Control Unit on a real FPV `.mp4` recording.

Examples:
    python run_video.py "2026110811243200 (1).mp4"
    python run_video.py "2026110811243200 (1).mp4" --headless --width 960
"""

from __future__ import annotations

import argparse
import os

from controller.control_unit import ControlUnit
from controller.video_backend import VideoFileBackend
from simulator.calibrate import find_recordings


def main() -> None:
    parser = argparse.ArgumentParser(description="Ex4 Control Unit Overlay on Real FPV Video")
    parser.add_argument("video", nargs="?", default=None, help="Path to input .mp4 recording")
    parser.add_argument("--width", type=int, default=960, help="Resize width for fast processing (default: 960)")
    parser.add_argument("--duration", type=float, default=0.0, help="Max seconds to process (0 = full video)")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV display window")
    parser.add_argument("--no-record", action="store_true", help="Disable saving raw/overlay videos & CSV")
    args = parser.parse_args()

    video_path = args.video
    if video_path is None:
        recs = find_recordings()
        if not recs:
            raise SystemExit("No .mp4 recordings found. Pass a video path explicitly.")
        video_path = recs[0]
        print(f"Auto-selected recording: {os.path.basename(video_path)}")

    backend = VideoFileBackend(video_path=video_path, max_width=args.width)
    unit = ControlUnit()

    try:
        summary = unit.run(
            backend=backend,
            duration_s=args.duration,
            display=not args.headless,
            record=not args.no_record,
            run_name="real_video",
            window_title="Ex4 Autonomous Control Unit (Real FPV Video)",
        )
    finally:
        backend.close()

    print("\n=== Real Video Processing Summary ===")
    print(f"Video            : {os.path.basename(video_path)}")
    print(f"Frames processed : {summary.frames}")
    print(f"Video duration   : {summary.duration_s:.2f} s")
    print(f"Processing speed : {summary.avg_fps:.1f} FPS")
    if summary.log_dir:
        print(f"Saved logs       : {summary.log_dir}")


if __name__ == "__main__":
    main()
