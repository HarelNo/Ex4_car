# Software Requirements Specification (SRS)
## Ex4: The Amazing Race — Real-Time Autonomous Control of Mini FPV RC Cars

### 1. Purpose & Scope
This document specifies the requirements for an end-to-end, fully autonomous driving framework for a 1:76 mini FPV RC car. The system must perceive the track from a live FPV camera stream, compute steering (`wheel: 0%–100%`) and throttle (`speed: 0%–100%`) commands in real time with zero human intervention, stay inside the lane, and maximize laps completed in 60 seconds.

### 2. Functional Requirements
- **FR-1 (Decoupled Architecture):** The Simulator (`simulator/`) and Control Unit (`controller/`) shall be strictly separated and communicate only via `shared/interfaces.py` (`CarBackend`, `ControlCommand`, `Telemetry`).
- **FR-2 (Recording-Calibrated Simulator):** The simulator shall load real FPV recordings to calibrate frame rate, aspect ratio, road color, lane marking brightness, and camera perspective, and shall simulate car kinematics, FPV rendering, out-of-lane detection, and lap timing.
- **FR-3 (Real-Time Lane Detection):** The Control Unit shall process raw BGR frames from any backend, detect the lane boundaries and center, and fit a smooth middle line.
- **FR-4 (Visual Overlay):** The Control Unit shall draw the computed middle line in **yellow** and overlay `Wheel: X%` and `Speed: Y%` in **green** text on every frame.
- **FR-5 (Autonomous Control Loop):** The Control Unit shall compute `wheel` (`0%–100%`, `50%` = straight, `55%` = slightly right) and `speed` (`0%–100%`, forward only) autonomously with zero human-in-the-loop.
- **FR-6 (Automatic Run Logging):** Every run (simulator, recorded video, or live car) shall automatically save:
  1. `raw.mp4` (original video at source FPS)
  2. `overlay.mp4` (annotated video at source FPS)
  3. `commands.csv` (`time,frame,wheel,speed` at exact source FPS)

### 3. Non-Functional Requirements
- **NFR-1 (Real-Time Performance):** End-to-end perception + control latency shall be under **40 ms/frame** (≥ 25 FPS) on a standard student laptop CPU without requiring a GPU.
- **NFR-2 (Sim-to-Real Portability):** Switching from the Simulator to the physical RC car shall require only swapping the `CarBackend` instance — zero edits to `controller/`.
- **NFR-3 (Accessibility / KISS):** Repository setup shall take ≤ 3 commands, depend only on `opencv-python` and `numpy`, and be clear for non-CS engineering students.
- **NFR-4 (Track Adaptability):** Lane detection shall adapt to different track layouts and classroom lighting via local contrast + HSV thresholding rather than hard-coded track coordinates.

### 4. Hardware Requirements
- **RC Vehicle:** Mini 1:76 FPV RC car with roof-mounted wide-angle camera (~25 FPS, 16:9) and wireless/PC control link.
- **Host Computer:** Standard Windows/macOS/Linux laptop (CPU-only sufficient; ≥ 4 GB RAM).
- **Track:** Dark rubber racing mat with white lane markings (~1.8 m × 1.1 m).

### 5. Software Requirements
- Python 3.10+ (tested on Python 3.12)
- `opencv-python >= 4.8.0`
- `numpy >= 1.24.0`
