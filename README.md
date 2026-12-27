# Ex4: The Amazing Race — Real-Time Autonomous Control of Mini FPV RC Cars

> **Goal:** Build an end-to-end, zero-human-in-the-loop autonomous driving framework for a mini FPV RC car that stays inside the lane and completes as many laps as possible in **1 minute** — kept **KISS and fun** for every student.

## Key Architecture Principle: Strict Decoupling

The **Simulator (`simulator/`)** and the **Control Unit (`controller/`)** are two completely separate modules that never import each other. Both talk through a single tiny contract in [`shared/interfaces.py`](shared/interfaces.py):

```
+-----------------------+      raw BGR frame + Telemetry      +-----------------------+
|   Vehicle Backend     | ----------------------------------> |     Control Unit      |
| - SimulatorBackend    |                                     | - LaneDetector (CV)   |
| - VideoFileBackend    | <---------------------------------- | - PIDSpeedController  |
| - RealCarBackend      |    ControlCommand(wheel, speed)     | - Overlay + RunLogger |
+-----------------------+                                     +-----------------------+
```

- **`wheel`**: `0%` (full left) — `50%` (straight) — `100%` (full right; e.g. `55%` is slightly right)
- **`speed`**: `0%` (stop) — `100%` (full forward; no reverse needed)

Swapping from the simulator to a real `.mp4` recording or the live RC car requires **zero changes** to the Control Unit.

## Folder Structure

```text
Ex4_car/
├── README.md                  # Quick start & project overview
├── requirements.txt           # Python dependencies (opencv-python, numpy)
├── run_sim.py                 # Run autonomous Control Unit on the Simulator
├── run_video.py               # Run autonomous Control Unit on a real FPV video
├── docs/
│   ├── SRS.md                 # Software Requirements Specification
│   └── RESULTS_TEMPLATE.md    # Ready-to-fill final race results & conclusion
├── shared/
│   ├── interfaces.py          # CarBackend ABC, ControlCommand, Telemetry
│   └── logger.py              # Auto-records raw.mp4, overlay.mp4, commands.csv
├── simulator/                 # 100% standalone recording-calibrated simulator
│   ├── calibrate.py           # Extracts FPS, resolution & road colors from real videos
│   ├── track.py               # Top-down Ex4 racing mat & out-of-lane / lap geometry
│   ├── physics.py             # 1:76 mini RC car bicycle kinematics
│   ├── renderer.py            # Fast perspective/homography FPV renderer (300+ FPS)
│   ├── sim_backend.py         # CarBackend implementation for the simulator
│   └── manual_drive.py        # Keyboard test drive (WASD) with live minimap
├── controller/                # 100% standalone OpenCV Control Unit
│   ├── lane_detector.py       # Real-time white-line & dark-road center detector
│   ├── pid_controller.py      # PID + lookahead curvature & dynamic speed control
│   ├── overlay.py             # Yellow middle line + green Wheel/Speed text
│   ├── control_unit.py        # Main real-time loop plugging into any CarBackend
│   └── video_backend.py       # CarBackend adapter for offline `.mp4` recordings
├── recordings/                # Place additional real FPV `.mp4` videos here
└── logs/                      # Auto-saved runs: raw.mp4, overlay.mp4, commands.csv
```

## Quick Start (3 Steps)

### 1. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Calibrate & Test-Drive the Simulator (Manual WASD)
```bash
python -m simulator.calibrate
python -m simulator.manual_drive
```
Use `W/S` for speed, `A/D` for steering, `R` to reset, `Q` to quit.

### 3. Run the Autonomous Control Unit
- **On the Simulator (1-minute autonomous race):**
  ```bash
  python run_sim.py --duration 60
  ```
- **On a Real FPV Recording (generates yellow middle line + green Wheel/Speed overlay + CSV):**
  ```bash
  python run_video.py "2026110811243200 (1).mp4"
  ```

Every run automatically saves `raw.mp4`, `overlay.mp4`, and `commands.csv` (`time,frame,wheel,speed`) inside `logs/<run_name>_<timestamp>/`.
