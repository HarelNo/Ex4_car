"""
Zero-Latency Wi-Fi FPV Camera + UDP Motor Control Backend
implementing `shared.interfaces.CarBackend`.

Hardware protocol (172.16.11.1 Mini FPV RC Car):
- Video : RTSP H.264 Baseline at `rtsp://172.16.11.1:554/live/ch00_1`
          Decoded directly via PyAV (`libavformat` + `libavcodec`) with:
            * `rtsp_transport=udp`, `fflags=nobuffer+discardcorrupt`,
              `flags=low_delay`, `max_delay=0`, `reorder_queue_size=0`,
              `probesize=32768`, `analyzeduration=0`
            * `codec_context.thread_count = 1` (eliminates 4-8 frame H.264
              multi-thread decode lag!)
            * `codec_context.flags |= LOW_DELAY`
            * C-level `libswscale` resize directly to target `(width, height)`
          (Automatically falls back to OpenCV if PyAV is not installed.)
- Motor : 16-byte UDP packet to `172.16.11.1:23458` at 20 Hz heartbeat:
    BASE = ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99
    byte[9]  = steering (0x05..0xFA, 0x80 = straight)
    byte[10] = throttle (0x80 = stop, >0x80 = forward, <0x80 = reverse)
    byte[14] = byte[9] ^ byte[10] ^ byte[11]  (XOR checksum)
"""

from __future__ import annotations

import os
import socket
import threading
import time
from typing import Optional

import cv2
import numpy as np

from shared.interfaces import CarBackend, ControlCommand, Telemetry

try:
    import av  # type: ignore
    _HAS_PYAV = True
except ImportError:
    av = None
    _HAS_PYAV = False


DEFAULT_CAR_IP = "172.16.11.1"
DEFAULT_CONTROL_PORT = 23458
DEFAULT_VIDEO_CMD_PORT = 23459
DEFAULT_VIDEO_RX_PORT = 1234
DEFAULT_CAR_RTSP_URL = "rtsp://172.16.11.1:554/live/ch00_1"

# WLtoys 6405 native raw-UDP H.264/HEVC handshake packets (from SnoopGER/wltoys-fpv-cockpit & lcgamboa)
HANDSHAKE_STOP = bytes.fromhex("a88a210006000000010000000000")
HANDSHAKE_START = bytes.fromhex("a88a200008000000010002000000d204")
UDP_VIDEO_MAGIC = 0x5AA56CC6

BASE_PACKET = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_OFFSET = 9
THROTTLE_OFFSET = 10
TRIM_OFFSET = 11
CHECKSUM_OFFSET = 14
CHECKSUM_INPUTS = (9, 10, 11)

CENTER_BYTE = 0x80
STEER_MIN_BYTE = 0x05         # full mechanical left lock
STEER_MAX_BYTE = 0xFA         # full mechanical right lock
THROTTLE_STOP_BYTE = 0x80
THROTTLE_MAX_FWD_BYTE = 0xD0  # strong indoor speed ceiling (~208); adjust live with W/S
THROTTLE_REV_BYTE = 0x6C      # responsive reverse


def build_udp_packet(steering_byte: int, throttle_byte: int, trim_byte: int = CENTER_BYTE) -> bytearray:
    """Build the 16-byte WLtoys 6401/6405 UDP drive packet with steering, throttle, trim & XOR checksum."""
    steering_byte = max(0, min(255, int(steering_byte)))
    throttle_byte = max(0, min(255, int(throttle_byte)))
    trim_byte = max(0x40, min(0xC0, int(trim_byte)))

    pkt = BASE_PACKET[:]
    pkt[STEERING_OFFSET] = steering_byte
    pkt[THROTTLE_OFFSET] = throttle_byte
    pkt[TRIM_OFFSET] = trim_byte

    checksum = 0
    for idx in CHECKSUM_INPUTS:
        checksum ^= pkt[idx]
    pkt[CHECKSUM_OFFSET] = checksum
    return pkt


class WiFiCameraBackend(CarBackend):
    """Zero-latency PyAV RTSP video + UDP 23458 motor control backend."""

    def __init__(
        self,
        url: str = DEFAULT_CAR_RTSP_URL,
        car_ip: str = DEFAULT_CAR_IP,
        control_port: int = DEFAULT_CONTROL_PORT,
        max_width: Optional[int] = 640,
        use_tcp: bool = True,
        enable_motors: bool = True,
        invert_steering: bool = False,
        max_fwd_byte: int = THROTTLE_MAX_FWD_BYTE,
        steering_trim_pct: float = -8.5,
    ) -> None:
        self.url = url
        self.car_ip = car_ip
        self.control_port = int(control_port)
        self.max_width = max_width
        self.use_tcp = use_tcp
        self.enable_motors = enable_motors
        self.invert_steering = invert_steering
        self.max_fwd_byte = max(THROTTLE_STOP_BYTE + 4, min(0xFF, int(max_fwd_byte)))
        self.steering_trim_pct = float(steering_trim_pct)
        self.active_transport = "UDP"
        self.decoder_name = "PyAV" if _HAS_PYAV else "OpenCV"

        self._av_container = None
        self._av_stream = None
        self._cap: Optional[cv2.VideoCapture] = None

        if _HAS_PYAV:
            first, fps = self._open_pyav(prefer_tcp=use_tcp)
        else:
            first, fps = self._open_opencv(prefer_tcp=use_tcp)

        self._fps = fps
        h, w = first.shape[:2]
        self._size = (w, h)

        # Shared video state
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._latest_frame: Optional[np.ndarray] = first
        self._running = True
        self._frame_index = 0
        self._start_time = time.perf_counter()
        self._new_frame_event.set()

        # Shared motor command state (20 Hz UDP heartbeat thread)
        self._cmd_lock = threading.Lock()
        self._steering_byte = CENTER_BYTE
        self._throttle_byte = THROTTLE_STOP_BYTE
        self._trim_byte = CENTER_BYTE
        self._last_cmd = ControlCommand(wheel=50.0, speed=0.0)
        self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        reader_target = self._pyav_reader_loop if self._av_container is not None else self._opencv_reader_loop
        self._video_thread = threading.Thread(target=reader_target, daemon=True)
        self._video_thread.start()

        self._motor_thread: Optional[threading.Thread] = None
        if self.enable_motors:
            self._motor_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._motor_thread.start()

    def _compute_target_size(self, w: int, h: int) -> tuple[int, int]:
        if self.max_width is not None and w > self.max_width:
            h = int(round(h * self.max_width / w))
            w = int(self.max_width)
        return (w, h)

    def _open_pyav(self, prefer_tcp: bool) -> tuple[np.ndarray, float]:
        transports = ["tcp", "udp"] if prefer_tcp else ["udp", "tcp"]
        last_err = ""
        for proto in transports:
            opts = {
                "rtsp_transport": proto,
                "fflags": "nobuffer+discardcorrupt",
                "flags": "low_delay",
                "max_delay": "0",
                "reorder_queue_size": "0",
                "probesize": "32768",
                "analyzeduration": "0",
            }
            try:
                container = av.open(self.url, options=opts, timeout=3.0)
                stream = container.streams.video[0]
                # Single-threaded LOW_DELAY decoding removes the 4-8 frame multi-thread H.264 buffer!
                stream.codec_context.thread_count = 1
                low_delay_flag = getattr(av.codec.context.Flags, "low_delay", None) or getattr(av.codec.context.Flags, "LOW_DELAY", 0)
                fast_flag = getattr(av.codec.context.Flags2, "fast", None) or getattr(av.codec.context.Flags2, "FAST", 0)
                if low_delay_flag:
                    stream.codec_context.flags |= low_delay_flag
                if fast_flag:
                    stream.codec_context.flags2 |= fast_flag

                # Read first decoded frame
                for packet in container.demux(stream):
                    for av_frame in packet.decode():
                        tw, th = self._compute_target_size(av_frame.width, av_frame.height)
                        bgr = av_frame.to_ndarray(format="bgr24", width=tw, height=th)
                        fps = float(stream.average_rate) if stream.average_rate else 30.0
                        if fps <= 1.0 or fps > 120.0:
                            fps = 30.0
                        self._av_container = container
                        self._av_stream = stream
                        self.active_transport = f"{proto.upper()}/PyAV"
                        return bgr, fps
                container.close()
                last_err = f"no frames decoded via {proto.upper()}"
            except Exception as exc:
                last_err = f"{proto.upper()}: {exc}"

        raise ConnectionError(
            f"Could not connect to Wi-Fi car stream at {self.url} ({last_err}). "
            "Make sure the car is powered on and your PC is connected to its Wi-Fi."
        )

    def _pyav_reader_loop(self) -> None:
        tw, th = self._size
        while self._running:
            container = self._av_container
            stream = self._av_stream
            if container is None or stream is None:
                # Attempt automatic reconnect if stream dropped
                try:
                    bgr, _ = self._open_pyav(prefer_tcp=self.use_tcp)
                    with self._lock:
                        self._latest_frame = bgr
                    self._new_frame_event.set()
                    continue
                except Exception:
                    time.sleep(0.3)
                    continue

            try:
                for packet in container.demux(stream):
                    if not self._running:
                        break
                    if packet.dts is None:
                        continue
                    try:
                        frames = packet.decode()
                    except Exception:
                        # Skip single corrupted packet without killing the video stream!
                        continue
                    if frames:
                        # Only convert the newest decoded frame in this packet
                        bgr = frames[-1].to_ndarray(format="bgr24", width=tw, height=th)
                        with self._lock:
                            self._latest_frame = bgr
                        self._new_frame_event.set()
            except Exception:
                pass

            # Stream ended or dropped: close and auto-reconnect cleanly
            if self._running:
                try:
                    container.close()
                except Exception:
                    pass
                self._av_container = None
                self._av_stream = None
                time.sleep(0.15)

    def _open_opencv(self, prefer_tcp: bool) -> tuple[np.ndarray, float]:
        transports = ["tcp", "udp"] if prefer_tcp else ["udp", "tcp"]
        last_err = ""
        for proto in transports:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{proto}|fflags;nobuffer+discardcorrupt|flags;low_delay|max_delay;0"
            )
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    tw, th = self._compute_target_size(frame.shape[1], frame.shape[0])
                    if (frame.shape[1], frame.shape[0]) != (tw, th):
                        frame = cv2.resize(frame, (tw, th))
                    fps = float(cap.get(cv2.CAP_PROP_FPS))
                    if fps <= 1.0 or fps > 120.0:
                        fps = 30.0
                    self._cap = cap
                    self.active_transport = f"{proto.upper()}/OpenCV"
                    return frame, fps
                last_err = f"opened via {proto.upper()} but failed to read first frame"
            else:
                last_err = f"failed to open via {proto.upper()}"
            cap.release()
        raise ConnectionError(f"Could not connect to {self.url} ({last_err}).")

    def _opencv_reader_loop(self) -> None:
        tw, th = self._size
        while self._running and self._cap is not None:
            if self._cap.grab():
                ok, frame = self._cap.retrieve()
                if ok and frame is not None:
                    if (frame.shape[1], frame.shape[0]) != (tw, th):
                        frame = cv2.resize(frame, (tw, th))
                    with self._lock:
                        self._latest_frame = frame
                    self._new_frame_event.set()
            else:
                time.sleep(0.002)

    def _heartbeat_loop(self) -> None:
        """Resend the current steering/throttle/trim UDP packet at 20 Hz."""
        while self._running:
            with self._cmd_lock:
                st = self._steering_byte
                th = self._throttle_byte
                tr = self._trim_byte
            try:
                pkt = build_udp_packet(st, th, tr)
                self._udp_sock.sendto(pkt, (self.car_ip, self.control_port))
            except OSError:
                pass
            time.sleep(0.05)

    def adjust_trim(self, delta: int) -> int:
        """Adjust WLtoys hardware steering trim byte (packet[11], 0x80 = neutral)."""
        with self._cmd_lock:
            self._trim_byte = max(0x40, min(0xC0, self._trim_byte + int(delta)))
            return self._trim_byte

    @property
    def trim_byte(self) -> int:
        with self._cmd_lock:
            return self._trim_byte

    def set_raw_bytes(self, steering_byte: int, throttle_byte: int) -> None:
        with self._cmd_lock:
            self._steering_byte = max(STEER_MIN_BYTE, min(STEER_MAX_BYTE, int(steering_byte)))
            self._throttle_byte = max(0x60, min(self.max_fwd_byte, int(throttle_byte)))

    def adjust_steering_trim_pct(self, delta_pct: float) -> float:
        """Adjust software steering center trim in wheel% (-25%..+25%, applied directly to byte[9])."""
        self.steering_trim_pct = float(np.clip(self.steering_trim_pct + delta_pct, -25.0, 25.0))
        return self.steering_trim_pct

    def send_command(self, cmd: ControlCommand) -> None:
        cmd = cmd.clamped()
        self._last_cmd = cmd

        # Servo deadband compensation: when a turn is requested (|wheel-50| >= 4%),
        # kick past the WLtoys 6401 mechanical linkage slack so the car always responds!
        raw_delta = (cmd.wheel - 50.0) / 50.0
        if abs(raw_delta) >= 0.08:
            sign = 1.0 if raw_delta > 0.0 else -1.0
            # Map [0.08..1.0] -> [0.24..1.0] smoothly
            boosted = sign * (0.24 + 0.76 * ((abs(raw_delta) - 0.08) / 0.92))
            wheel_after_db = 50.0 + 50.0 * boosted
        else:
            wheel_after_db = cmd.wheel

        effective_wheel = float(np.clip(wheel_after_db + self.steering_trim_pct, 0.0, 100.0))
        steer_norm = (effective_wheel - 50.0) / 50.0
        if self.invert_steering:
            steer_norm = -steer_norm
        steering_byte = int(round(CENTER_BYTE + steer_norm * (STEER_MAX_BYTE - CENTER_BYTE)))

        if cmd.speed <= 1.0:
            throttle_byte = THROTTLE_STOP_BYTE
        else:
            # Gentle crawl starting at 0x87 (+7 above stop) so 10-20% is smooth on foam mats
            min_move = THROTTLE_STOP_BYTE + 7
            throttle_byte = int(round(min_move + (cmd.speed / 100.0) * (self.max_fwd_byte - min_move)))

        self.set_raw_bytes(steering_byte, throttle_byte)

    def stop_and_center(self) -> None:
        self.set_raw_bytes(CENTER_BYTE, THROTTLE_STOP_BYTE)
        pkt = build_udp_packet(CENTER_BYTE, THROTTLE_STOP_BYTE)
        for _ in range(8):
            try:
                self._udp_sock.sendto(pkt, (self.car_ip, self.control_port))
            except OSError:
                pass
            time.sleep(0.03)

    @property
    def raw_state(self) -> tuple[int, int]:
        with self._cmd_lock:
            return self._steering_byte, self._throttle_byte

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    def wait_for_frame(self, timeout_s: float = 0.05) -> bool:
        got = self._new_frame_event.wait(timeout=timeout_s)
        self._new_frame_event.clear()
        return got

    def reset(self) -> tuple[np.ndarray, Telemetry]:
        self._frame_index = 0
        self._start_time = time.perf_counter()
        self.send_command(ControlCommand(wheel=50.0, speed=0.0))
        frame, tel = self.get_frame()
        if frame is None:
            raise RuntimeError("No frame available from Wi-Fi camera.")
        return frame, tel

    def get_frame(self) -> tuple[Optional[np.ndarray], Telemetry]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
        tel = Telemetry(
            timestamp=time.perf_counter() - self._start_time,
            frame_index=self._frame_index,
        )
        self._frame_index += 1
        return frame, tel

    def close(self) -> None:
        self._running = False
        self._new_frame_event.set()
        if self._motor_thread is not None and self._motor_thread.is_alive():
            self._motor_thread.join(timeout=0.5)
        if self.enable_motors:
            self.stop_and_center()
        if self._video_thread.is_alive():
            self._video_thread.join(timeout=1.0)
        if self._av_container is not None:
            try:
                self._av_container.close()
            except Exception:
                pass
        if self._cap is not None:
            self._cap.release()
        self._udp_sock.close()
