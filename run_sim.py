"""
Entry point: Run the standalone Control Unit on the standalone FPV Simulator.

Examples:
    python run_sim.py                    # 60-second live visual race + auto logging
    python run_sim.py --headless         # Fast benchmark (no GUI window)
    python run_sim.py --duration 60      # Exact 1-minute race
"""

from __future__ import annotations

import argparse

from controller.control_unit import ControlUnit
from simulator.sim_backend import SimulatorBackend


def main() -> None:
    parser = argparse.ArgumentParser(description="Ex4 Autonomous Race on FPV Simulator")
    parser.add_argument("--duration", type=float, default=60.0, help="Race duration in seconds (default: 60)")
    parser.add_argument("--width", type=int, default=960, help="Simulator render width in pixels (default: 960)")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV display window")
    parser.add_argument("--no-record", action="store_true", help="Disable saving raw/overlay videos & CSV")
    args = parser.parse_args()

    backend = SimulatorBackend(render_width=args.width)
    unit = ControlUnit()

    try:
        summary = unit.run(
            backend=backend,
            duration_s=args.duration,
            display=not args.headless,
            record=not args.no_record,
            run_name="sim_race",
            window_title="Ex4 Autonomous Race (Simulator)",
        )
    finally:
        backend.close()

    print("\n=== Simulator Race Summary ===")
    print(f"Frames processed : {summary.frames}")
    print(f"Sim duration     : {summary.duration_s:.2f} s")
    print(f"Processing speed : {summary.avg_fps:.1f} FPS")
    print(f"Laps completed   : {summary.laps}")
    print(f"Best lap time    : {summary.best_lap_s:.2f} s" if summary.best_lap_s else "Best lap time    : N/A")
    print(f"Out-of-lane hits : {summary.out_of_lane_count}")
    if summary.log_dir:
        print(f"Saved logs       : {summary.log_dir}")


if __name__ == "__main__":
    main()
