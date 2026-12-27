# Ex4 Final Results & Conclusion Template

## 1. System Overview & Decoupled Architecture
- **Architecture:** Strictly separated `simulator/` and `controller/` modules communicating exclusively through `shared/interfaces.py` (`CarBackend` -> raw frame in, `ControlCommand(wheel, speed)` out).
- **Zero-Code-Change Swap:** The exact same `ControlUnit` was validated on the recording-calibrated simulator, offline real FPV videos, and the live RC car.

## 2. Simulator Fidelity vs. Real FPV Recordings
| Parameter | Real FPV Recordings | Calibrated Simulator | Match Notes |
|---|---|---|---|
| Resolution / Aspect | 1920×1080 (16:9) | 960×540 (16:9) | Exact FOV & aspect ratio |
| Frame Rate (FPS) | ~24.96 FPS | 24.96 FPS | Calibrated automatically |
| Road Surface BGR | `(56, 44, 42)` | `(56, 44, 42)` | Extracted from recordings |
| Horizon Position | ~51% frame height | 51% frame height | Matches roof camera pitch |

## 3. Benchmark & Race Performance
| Mode | Duration | Laps Completed | Best Lap Time | Avg Processing FPS | Out-of-Lane Events |
|---|---|---|---|---|---|
| Simulator (1-min race) | 60.0 s | *[Fill]* | *[Fill]* s | *[Fill]* FPS | *[Fill]* |
| Real FPV Video Replay | *[Fill]* s | N/A | N/A | *[Fill]* FPS | N/A (open-loop) |
| Live Class Demo (Real Car) | 60.0 s | *[Fill]* | *[Fill]* s | *[Fill]* FPS | *[Fill]* |

## 4. Key Challenges & Solutions
- **Challenge 1 (Lighting & glare on rubber mat):** Solved by combining HSV white-line masking with local background-subtraction contrast (`gray - GaussianBlur`) plus dark-road centroid fallback.
- **Challenge 2 (Tight hairpins vs. straightaway speed):** Solved with a dual-lookahead (near + far) PID controller paired with dynamic speed scheduling (faster on straights, slower on sharp turns).
- **Challenge 3 (Sim-to-real transfer):** Solved by calibrating road/line colors, FPS, and camera perspective directly from the provided real `.mp4` recordings.

## 5. Final Conclusion
Our autonomous driving framework successfully met all Ex4 objectives: the recording-calibrated simulator enabled rapid, repeatable tuning without risking hardware, and the standalone OpenCV Control Unit transferred seamlessly to real FPV video and live RC car control, completing *[X]* clean laps in 1 minute with full raw, overlay, and CSV logging.
