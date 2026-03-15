"""Background-threaded webcam capture with non-blocking frame access.

Provides ``get_frame()`` so that Thread 4 can retrieve the latest camera
frame without blocking any other thread.  Degrades gracefully when no
camera device is available — ``start()`` returns ``False`` and the audio
pipeline continues normally.
"""

from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np
import numpy.typing as npt

from utils.logger import get_logger

logger = get_logger(__name__)


class CameraCapture:
    """Captures frames from a webcam in a background thread.

    Provides :meth:`get_frame` for non-blocking access to the latest frame.
    If the camera device is not available, :meth:`start` returns ``False``
    and the rest of the application continues without vision.

    Args:
        device_index: OpenCV device index (``0`` = default webcam).
        fps: Target capture rate in frames per second.
    """

    def __init__(self, device_index: int = 0, fps: int = 15) -> None:
        self._device_index = device_index
        self._fps = fps
        self._frame: npt.NDArray[np.uint8] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._available = False
        self._cap = None

    # ── Public API ───────────────────────────────────────────────────────

    @property
    def is_available(self) -> bool:
        """Whether the camera was successfully opened."""
        return self._available

    def start(self) -> bool:
        """Start the capture thread.

        Returns:
            ``True`` if the camera opened successfully, ``False`` otherwise.
            A ``False`` return is **not** an error — the audio pipeline
            should continue normally.
        """
        # ── Pick video source: bridge (WSL2) or local cv2 ────────────────
        from dotenv import load_dotenv
        load_dotenv()
        use_bridge = os.getenv("USE_VIDEO_BRIDGE", "false").lower() == "true"

        if use_bridge:
            try:
                from vision.camera_bridge import BridgeCamera

                bridge = BridgeCamera()
                bridge.start()
                try:
                    bridge.start_mjpeg_server(port=8765)
                except Exception as e:
                    logger.warning("Could not start MJPEG server: %s", e)
                # Give the bridge a moment to accept connections
                time.sleep(1.0)
                cap = bridge  # type: ignore[assignment]
                logger.info("Using BridgeCamera (video bridge mode)")
            except Exception as exc:
                logger.warning(
                    "BridgeCamera init failed — falling back to cv2: %s", exc,
                )
                cap = cv2.VideoCapture(self._device_index)
        else:
            cap = cv2.VideoCapture(self._device_index)

        if not use_bridge and not cap.isOpened():
            logger.warning(
                "Camera device %d not available — vision module disabled",
                self._device_index,
            )
            cap.release()
            return False

        self._cap = cap
        self._available = True
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(cap,),
            name="camera_thread",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Camera capture started (device=%d, target_fps=%d)",
            self._device_index,
            self._fps,
        )
        return True

    def get_frame(self) -> npt.NDArray[np.uint8] | None:
        """Return a copy of the latest captured frame, or ``None``.

        Thread-safe — may be called from any thread.
        """
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def update_face_snapshots(self, snapshots: list) -> None:
        """Pass snapshots down to the underlying camera if supported."""
        if self._cap is not None and hasattr(self._cap, 'update_face_snapshots'):
            self._cap.update_face_snapshots(snapshots)

    def stop(self) -> None:
        """Signal the capture thread to stop and wait for it to finish."""
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._available = False
        logger.info("Camera capture stopped")

    # ── Internal ─────────────────────────────────────────────────────────

    def _capture_loop(self, cap: cv2.VideoCapture) -> None:
        """Read frames at ``_fps`` and store the latest one.

        Any exception on a single frame is logged and skipped — a bad
        frame never crashes the vision thread.
        """
        interval = 1.0 / self._fps

        try:
            while not self._stop.is_set():
                try:
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        with self._lock:
                            self._frame = frame
                except Exception as exc:
                    logger.debug("Camera read error (skipping frame): %s", exc)
                time.sleep(interval)
        finally:
            cap.release()
            logger.info("Camera device released")
