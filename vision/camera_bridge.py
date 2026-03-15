"""WSL2 camera receiver — drop-in replacement for ``cv2.VideoCapture``.

Receives pickled numpy frames from ``video_bridge.py`` running on Windows
via a TCP socket.  Implements a ``read()`` / ``release()`` API compatible
with the ``CameraCapture`` class in ``vision/capture.py``.

Thread-safe — the receive loop runs in a daemon thread and updates the
latest frame under a lock.  If the bridge disconnects the receiver
automatically waits for a reconnection.

Environment variables:
    VIDEO_BRIDGE_HOST: Bind address for the server socket (default ``0.0.0.0``).
    VIDEO_BRIDGE_PORT: TCP port for the video bridge (default ``9877``).
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import pickle
import socket
import struct
import threading

import numpy as np
import numpy.typing as npt

from utils.logger import get_logger

logger = get_logger(__name__)

_BRIDGE_HOST: str = os.getenv("VIDEO_BRIDGE_HOST", "0.0.0.0")
_BRIDGE_PORT: int = int(os.getenv("VIDEO_BRIDGE_PORT", "9877"))


class BridgeCamera:
    """Mimics ``cv2.VideoCapture`` API for TCP-bridged webcam frames.

    Usage::

        cam = BridgeCamera()
        cam.start()
        ret, frame = cam.read()
        cam.release()
    """

    def __init__(self, host: str = _BRIDGE_HOST, port: int = _BRIDGE_PORT) -> None:
        self._host = host
        self._port = port
        self._frame: npt.NDArray[np.uint8] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False
        
        self._face_snapshots: list = []
        self._snapshot_lock = threading.Lock()

    # ── Public API ───────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the receiver thread."""
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._recv_loop,
            name="video_bridge_recv",
            daemon=True,
        )
        self._thread.start()
        logger.info("BridgeCamera receiver started on %s:%d", self._host, self._port)

    def is_opened(self) -> bool:
        """Whether the bridge is currently connected."""
        return self._connected

    def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
        """Return ``(True, frame)`` or ``(False, None)``."""
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self) -> None:
        """Signal the receiver thread to stop."""
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._connected = False
        logger.info("BridgeCamera released")

    def update_face_snapshots(self, snapshots: list) -> None:
        """Called by Thread 4 after face_tracker runs. Thread-safe."""
        with self._snapshot_lock:
            self._face_snapshots = list(snapshots)

    def get_face_snapshots(self) -> list:
        with self._snapshot_lock:
            return list(self._face_snapshots)

    def _annotate_frame(self, frame: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Draw bounding boxes + speaker labels on frame before MJPEG encoding."""
        import cv2

        annotated = frame.copy()
        snapshots = self.get_face_snapshots()

        speaker_colors_bgr = {
            "Speaker_A": (100, 200,   0),   # green  (BGR)
            "Speaker_B": (  0, 140, 255),   # orange (BGR)
            "Speaker_C": (200,   0, 200),   # purple (BGR)
            "Speaker_D": (255, 180,   0),   # blue   (BGR)
            "unknown":   (120, 120, 120),   # gray   (BGR)
        }

        for snap in snapshots:
            if not hasattr(snap, 'bbox') or snap.bbox is None:
                continue

            x1, y1, w, h = snap.bbox
            x2 = x1 + w
            y2 = y1 + h
            
            # Clamp to frame bounds
            height, width = annotated.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)

            speaker_id = getattr(snap, 'speaker_id', None) or "unknown"
            is_speaking = getattr(snap, 'is_speaking', False)
            color = speaker_colors_bgr.get(speaker_id, (120, 120, 120))
            thickness = 3 if is_speaking else 2

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Build label text
            display_name = getattr(snap, 'display_name', None)
            is_mapped = not speaker_id.startswith("Face_") and speaker_id != "unknown"
            
            label = display_name if display_name else speaker_id
            
            if is_speaking:
                label += " [speaking]"
            elif not is_mapped:
                label = f"{label} (unmapped)"
            else:
                label = f"{label} (mapped)"

            # Draw label background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.45
            font_thick = 1
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thick)
            label_y = max(y1 - 4, th + 4)
            cv2.rectangle(annotated,
                          (x1, label_y - th - 4),
                          (x1 + tw + 6, label_y + baseline),
                          color, -1)
            cv2.putText(annotated, label,
                        (x1 + 3, label_y),
                        font, font_scale, (255, 255, 255), font_thick)

        return annotated

    def start_mjpeg_server(self, port: int = 8765) -> None:
        """Serve latest frame as MJPEG on http://localhost:{port}/video."""
        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass  # silence access logs

            def do_GET(self):
                if self.path != "/video":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                import cv2
                import time
                try:
                    while True:
                        with bridge._lock:
                            frame = bridge._frame
                        if frame is not None:
                            annotated = bridge._annotate_frame(frame)
                            _, buf = cv2.imencode(
                                ".jpg", annotated,
                                [cv2.IMWRITE_JPEG_QUALITY, 60]
                            )
                            jpg = buf.tobytes()
                            self.wfile.write(
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n\r\n"
                                + jpg + b"\r\n"
                            )
                        time.sleep(0.04)  # ~25 fps
                except Exception:
                    pass

        server = HTTPServer(("0.0.0.0", port), _Handler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        logger.info("MJPEG server started at http://localhost:%d/video", port)

    # ── Internal ─────────────────────────────────────────────────────────

    def _recv_loop(self) -> None:
        """Accept connections and receive serialised frames."""
        while not self._stop.is_set():
            server: socket.socket | None = None
            try:
                server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.bind((self._host, self._port))
                server.listen(1)
                server.settimeout(2.0)
                logger.info(
                    "BridgeCamera waiting for video bridge on port %d …",
                    self._port,
                )

                try:
                    conn, addr = server.accept()
                except socket.timeout:
                    server.close()
                    continue

                logger.info("Video bridge connected from %s", addr)
                self._connected = True
                conn.settimeout(5.0)

                while not self._stop.is_set():
                    raw_len = self._recv_exactly(conn, 4)
                    if raw_len is None:
                        break
                    size = struct.unpack(">I", raw_len)[0]
                    data = self._recv_exactly(conn, size)
                    if data is None:
                        break
                    
                    import cv2
                    buf = np.frombuffer(data, dtype=np.uint8)
                    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    
                    if frame is not None:
                        with self._lock:
                            self._frame = frame

                self._connected = False
                conn.close()
                server.close()
                logger.info("Video bridge disconnected — waiting for reconnect")

            except Exception as exc:
                logger.warning("BridgeCamera recv error: %s", exc)
                if server is not None:
                    try:
                        server.close()
                    except Exception:
                        pass

    def _recv_exactly(self, conn: socket.socket, n: int) -> bytes | None:
        """Receive exactly *n* bytes, or ``None`` on disconnect/stop."""
        buf = bytearray()
        while len(buf) < n:
            try:
                chunk = conn.recv(n - len(buf))
                if not chunk:
                    return None
                buf.extend(chunk)
            except socket.timeout:
                if self._stop.is_set():
                    return None
        return bytes(buf)
