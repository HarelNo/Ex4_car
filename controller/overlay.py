"""
Visual overlay renderer for the Control Unit & Road Detection App.

Draws:
- Semi-transparent green road-ahead corridor between Left & Right limiting lines
- Left limiting line (cyan) & Right limiting line (orange)
- Detected partial middle-dash points + smooth road middle line in YELLOW
- "Wheel: X%" and "Speed: Y%" in GREEN (matching I2SE_Exe4.docx.pdf)
"""

from __future__ import annotations

import cv2
import numpy as np

from controller.lane_detector import LaneDetectionResult
from shared.interfaces import ControlCommand, Telemetry


def draw_overlay(
    frame_bgr: np.ndarray,
    lane: LaneDetectionResult,
    cmd: ControlCommand,
    telemetry: Telemetry | None = None,
    show_corridor: bool = True,
) -> np.ndarray:
    """Return a copy of `frame_bgr` annotated with detected road lines & controls."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    thick_line = max(2, int(round(w / 240.0)))

    # 1. Shaded road-ahead corridor between Left and Right limiting lines
    if show_corridor and len(lane.left_points) >= 2 and len(lane.right_points) >= 2:
        poly_pts = np.array(
            lane.left_points + list(reversed(lane.right_points)),
            dtype=np.int32,
        )
        shade = out.copy()
        cv2.fillPoly(shade, [poly_pts], (40, 150, 40))
        cv2.addWeighted(shade, 0.25, out, 0.75, 0.0, out)

    # 2. Left limiting line (cyan) & Right limiting line (orange)
    if show_corridor and len(lane.left_points) >= 2:
        l_pts = np.array(lane.left_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [l_pts], False, (255, 220, 0), thick_line, cv2.LINE_AA)
    if show_corridor and len(lane.right_points) >= 2:
        r_pts = np.array(lane.right_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [r_pts], False, (0, 140, 255), thick_line, cv2.LINE_AA)

    # 3. Partial middle-dash hits (small bright dots) + fitted middle line in YELLOW
    if show_corridor:
        for dx, dy in lane.dash_points:
            cv2.circle(out, (dx, dy), max(3, thick_line), (0, 255, 255), -1, cv2.LINE_AA)

    if len(lane.center_points) >= 2:
        pts = np.array(lane.center_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            out,
            [pts],
            isClosed=False,
            color=(0, 255, 255),
            thickness=max(3, int(round(w / 180.0))),
            lineType=cv2.LINE_AA,
        )

    # 4. Draw "Wheel: X%" and "Speed: Y%" in GREEN (right-middle, like the Ex4 example)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.65, w / 1100.0)
    thick = max(2, int(round(scale * 2.5)))
    text_x = int(w * 0.68)
    text_y = int(h * 0.72)
    line_gap = int(34 * scale)

    wheel_txt = f"Wheel: {cmd.wheel:.0f}%"
    speed_txt = f"Speed: {cmd.speed:.0f}%"

    cv2.putText(out, wheel_txt, (text_x + 2, text_y + 2), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(out, speed_txt, (text_x + 2, text_y + line_gap + 2), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(out, wheel_txt, (text_x, text_y), font, scale, (0, 255, 0), thick, cv2.LINE_AA)
    cv2.putText(out, speed_txt, (text_x, text_y + line_gap), font, scale, (0, 255, 0), thick, cv2.LINE_AA)

    # 5. Subtle top-left telemetry + 3-line lock indicator
    if telemetry is not None:
        l_tag = "L" if lane.has_left else "-"
        c_tag = "C" if lane.has_center else "-"
        r_tag = "R" if lane.has_right else "-"
        hud = f"t={telemetry.timestamp:5.1f}s | Lines:[{l_tag}|{c_tag}|{r_tag}] | Laps:{telemetry.lap_count} | Off-lane:{telemetry.out_of_lane_count}"
        hud_color = (0, 0, 255) if telemetry.out_of_lane else (0, 255, 0)
        cv2.putText(out, hud, (14, int(30 * scale)), font, scale * 0.72, (0, 0, 0), thick + 1, cv2.LINE_AA)
        cv2.putText(out, hud, (14, int(30 * scale)), font, scale * 0.72, hud_color, max(1, thick - 1), cv2.LINE_AA)

    return out
