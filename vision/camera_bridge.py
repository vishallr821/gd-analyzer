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
                            _, buf = cv2.imencode(
                                ".jpg", frame,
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
