"""Camera access helpers for external ESP32-CAM (USB UVC, USB Serial, or CameraWebServer via COM)."""

import re
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


class SerialCameraCapture:
    """VideoCapture-compatible wrapper for an ESP32 camera streaming JPEGs over USB Serial."""

    def __init__(self, port: str, baud: int = 921600, timeout: float = 0.5) -> None:
        import serial  # type: ignore

        self._ser = serial.Serial(port, baudrate=baud, timeout=timeout)
        self._ser.dtr = False
        self._ser.rts = False
        self._buffer = bytearray()
        self._opened = self._ser.is_open

    def isOpened(self) -> bool:
        return self._opened and self._ser.is_open

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.isOpened():
            return False, None

        deadline = time.time() + 3.0
        while time.time() < deadline:
            waiting = self._ser.in_waiting
            chunk = self._ser.read(waiting if waiting > 0 else 1024)
            if chunk:
                self._buffer.extend(chunk)

            start = self._buffer.find(b"\xff\xd8")
            if start == -1:
                if len(self._buffer) > 1:
                    del self._buffer[:-1]
                continue

            if start > 0:
                del self._buffer[:start]

            end = self._buffer.find(b"\xff\xd9", 2)
            if end != -1:
                jpg_bytes = bytes(self._buffer[: end + 2])
                del self._buffer[: end + 2]
                frame = cv2.imdecode(
                    np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if frame is not None:
                    return True, frame

        return False, None

    def release(self) -> None:
        self._opened = False
        if self._ser.is_open:
            self._ser.close()


def _create_cv2_capture(source) -> cv2.VideoCapture:
    return cv2.VideoCapture(source)


def list_available_cameras(max_index: int = 5) -> List[int]:
    """Return OpenCV camera indices that successfully open and yield a frame."""
    available: List[int] = []
    for idx in range(max_index):
        cap = _create_cv2_capture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(idx)
        cap.release()
    return available


def list_serial_ports() -> List[Tuple[str, str]]:
    """Return list of (port, description) for connected USB/Serial COM devices."""
    try:
        import serial.tools.list_ports as lp  # type: ignore

        return [(p.device, p.description or "") for p in lp.comports()]
    except Exception:
        return []


def find_esp32_serial_port() -> Optional[str]:
    """Auto-detect a likely ESP32 / USB-UART COM port if present."""
    ports = list_serial_ports()
    if not ports:
        return None
    keywords = ("ch340", "cp210", "ftdi", "usb", "esp32", "uart", "jtag")
    for device, desc in ports:
        desc_lower = desc.lower()
        if "bluetooth" in desc_lower:
            continue
        if any(kw in desc_lower for kw in keywords):
            return device
    return None


def _discover_esp32_stream_url_from_serial(
    port: str, baud: int = 115200, wait_seconds: float = 10.0
) -> Tuple[Optional[str], bool]:
    """Read ESP32 boot/serial output to check for CameraWebServer URL or raw JPEG bytes.

    Returns (url, is_raw_jpeg).
    """
    import serial  # type: ignore

    ser = serial.Serial(port, baudrate=baud, timeout=0.25)
    ser.dtr = False
    ser.rts = False
    buf = bytearray()
    try:
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            waiting = ser.in_waiting
            chunk = ser.read(waiting if waiting > 0 else 256)
            if chunk:
                buf.extend(chunk)
                if b"\xff\xd8" in buf:
                    return None, True
                text = buf.decode("utf-8", errors="ignore")
                match = re.search(r"https?://\d+\.\d+\.\d+\.\d+(?::\d+)?", text)
                if match:
                    return match.group(0), False
    finally:
        ser.close()

    return None, False


def open_camera(
    camera_index: Optional[int] = None,
    serial_port: Optional[str] = None,
    baud: int = 921600,
    stream_url: Optional[str] = None,
    allow_laptop_cam: bool = True,
):
    """Open the configured camera (laptop webcam by default, or external ESP32-CAM if specified).

    Priority:
    1. Explicit `stream_url` (ESP32-CAM MJPEG URL)
    2. Explicit `camera_index` (e.g. 0 for built-in laptop camera, 1+ for external USB)
    3. Explicit or auto-detected ESP32 USB Serial COM port
    4. External USB/UVC camera indices (1..4)
    5. Laptop built-in camera (index 0) when `allow_laptop_cam=True`
    """
    if stream_url:
        cap = _create_cv2_capture(stream_url)
        return cap, f"ESP32 Stream ({stream_url})"

    if camera_index is not None:
        cap = _create_cv2_capture(camera_index)
        label = "Built-in Laptop Camera #0" if camera_index == 0 else f"USB/UVC Camera #{camera_index}"
        return cap, label

    if not serial_port:
        for idx in (1, 2, 3, 4):
            cap = _create_cv2_capture(idx)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    return cap, f"External USB Camera #{idx}"
            cap.release()
        serial_port = find_esp32_serial_port()

    if serial_port:
        base_url, is_raw_jpeg = _discover_esp32_stream_url_from_serial(serial_port)
        if base_url:
            candidates = [f"{base_url}:81/stream", f"{base_url}/stream"]
            for url in candidates:
                cap = _create_cv2_capture(url)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        return cap, f"ESP32-CAM Stream ({url} via {serial_port})"
                cap.release()
            raise RuntimeError(
                f"ESP32-CAM on {serial_port} is running Wi-Fi CameraWebServer at {base_url}, "
                f"but {candidates[0]} is unreachable from this PC. "
                "Connect this PC to the same Wi-Fi network as the ESP32-CAM (and disable AP/client isolation), "
                "or flash USB-Serial/UVC camera firmware onto the ESP32-CAM."
            )

        if is_raw_jpeg:
            cap = SerialCameraCapture(serial_port, baud=baud)
            return cap, f"ESP32 USB Serial ({serial_port} @ {baud})"

        # Fallback to trying raw serial at requested baud if nothing was printed at 115200
        cap = SerialCameraCapture(serial_port, baud=baud)
        return cap, f"ESP32 USB Serial ({serial_port} @ {baud})"

    if allow_laptop_cam:
        cap = _create_cv2_capture(0)
        return cap, "Built-in Laptop Camera #0"

    raise RuntimeError(
        "No external ESP32/USB camera detected. "
        "Checked OpenCV USB indices 1-4 and USB Serial COM ports."
    )
