"""
audio_capture.py

Dual-mode audio capture:
- SOCKET mode (default in WSL2): receives PCM from audio_bridge.py on Windows
- DIRECT mode: opens mic directly via PyAudio (works on native Windows/Linux)

Mode is selected automatically based on USE_AUDIO_BRIDGE in .env
"""

import socket
import struct
import threading
import queue
import pyaudio
import numpy as np
import os
from utils.logger import get_logger

logger = get_logger(__name__)

SOCKET_HOST = os.getenv("AUDIO_BRIDGE_HOST", "127.0.0.1")
SOCKET_PORT = int(os.getenv("AUDIO_BRIDGE_PORT", "9876"))
USE_BRIDGE  = os.getenv("USE_AUDIO_BRIDGE", "true").lower() == "true"


class AudioCapture:
    """
    Captures audio either from a Windows mic bridge (WSL2 mode)
    or directly from PyAudio (native mode).
    Calls callback(pcm_bytes) for every chunk received.
    """

    def __init__(self, settings=None, sample_rate: int = 16000,
                 chunk_ms: int = 30, device_index: int | None = None):
        # Accept either a Settings object or direct params
        if settings is not None and hasattr(settings, 'SAMPLE_RATE'):
            self.sample_rate  = settings.SAMPLE_RATE
            self.chunk_frames = int(settings.SAMPLE_RATE * settings.CHUNK_DURATION_MS / 1000)
            self.device_index = None
        else:
            self.sample_rate  = sample_rate
            self.chunk_frames = int(sample_rate * chunk_ms / 1000)
            self.device_index = device_index
        self._stop        = threading.Event()
        self._thread: threading.Thread | None = None

    def start_stream(self, callback):
        """Start capturing. callback(pcm_bytes) called per chunk."""
        self._stop.clear()
        if USE_BRIDGE:
            logger.info(f"Audio mode: SOCKET BRIDGE ({SOCKET_HOST}:{SOCKET_PORT})")
            self._thread = threading.Thread(
                target=self._socket_loop, args=(callback,), daemon=True
            )
        else:
            logger.info("Audio mode: DIRECT PyAudio")
            self._thread = threading.Thread(
                target=self._pyaudio_loop, args=(callback,), daemon=True
            )
        self._thread.start()

    def stop_stream(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        logger.info("Audio stream stopped")

    # ── SOCKET MODE ───────────────────────────────────────────────────────────

    def _socket_loop(self, callback):
        """
        Receives length-prefixed PCM chunks from audio_bridge.py on Windows.
        Reconnects automatically if connection drops.
        """
        while not self._stop.is_set():
            try:
                server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.bind(("0.0.0.0", SOCKET_PORT))
                server.listen(1)
                server.settimeout(2.0)
                logger.info(f"Waiting for Windows audio bridge on port {SOCKET_PORT}...")

                try:
                    conn, addr = server.accept()
                except socket.timeout:
                    server.close()
                    continue

                logger.info(f"Audio bridge connected from {addr}")
                conn.settimeout(30.0)

                while not self._stop.is_set():
                    raw_len = self._recv_exactly(conn, 4)
                    if raw_len is None:
                        break
                    chunk_len = struct.unpack(">I", raw_len)[0]
                    chunk = self._recv_exactly(conn, chunk_len)
                    if chunk is None:
                        break
                    callback(chunk)

                conn.close()
                server.close()
                logger.warning("Audio bridge disconnected — waiting for reconnect")

            except Exception as e:
                logger.error(f"Socket audio error: {e}")
                try:
                    server.close()
                except Exception:
                    pass

    def _recv_exactly(self, conn, n: int) -> bytes | None:
        data = bytearray()
        while len(data) < n:
            try:
                chunk = conn.recv(n - len(data))
                if not chunk:
                    return None
                data.extend(chunk)
            except socket.timeout:
                if self._stop.is_set():
                    return None
        return bytes(data)

    # ── DIRECT PYAUDIO MODE ───────────────────────────────────────────────────

    def _pyaudio_loop(self, callback):
        """Direct mic capture via PyAudio. Works on Windows/native Linux."""
        p = pyaudio.PyAudio()
        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=4096,
            )
            logger.info("PyAudio stream opened")
            while not self._stop.is_set():
                data = stream.read(self.chunk_frames, exception_on_overflow=False)
                callback(data)
            stream.stop_stream()
            stream.close()
        except Exception as e:
            logger.error(f"PyAudio error: {e}")
        finally:
            p.terminate()

    @staticmethod
    def list_input_devices() -> list[dict]:
        """List available mic devices. Only works in direct mode."""
        p = pyaudio.PyAudio()
        devices = []
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if info["maxInputChannels"] > 0:
                devices.append({"index": i, "name": info["name"]})
        p.terminate()
        return devices