"""PyAudio microphone streaming for real-time audio capture."""

from __future__ import annotations

from typing import Any, Callable

import pyaudio

from models.schemas import Settings
from utils.logger import get_logger

logger = get_logger(__name__)

# PyAudio format constant for 16-bit signed PCM
_PA_FORMAT = pyaudio.paInt16
_CHANNELS = 1
_BYTES_PER_SAMPLE = 2  # 16-bit = 2 bytes


class AudioCapture:
    """Captures audio from a microphone using PyAudio.

    Reads fixed-duration chunks of raw PCM bytes from the default (or selected)
    input device and delivers them to a caller-supplied callback.

    Args:
        settings: Application settings providing ``SAMPLE_RATE`` and
            ``CHUNK_DURATION_MS``.
        device_index: Optional PyAudio device index.  When ``None`` the
            system default input device is used.
    """

    def __init__(
        self,
        settings: Settings,
        device_index: int | None = None,
    ) -> None:
        self._sample_rate: int = settings.SAMPLE_RATE
        self._chunk_duration_ms: int = settings.CHUNK_DURATION_MS
        self._frames_per_chunk: int = int(
            self._sample_rate * self._chunk_duration_ms / 1000
        )
        self._device_index: int | None = device_index

        self._pa: pyaudio.PyAudio | None = None
        self._stream: pyaudio.Stream | None = None
        self._callback: Callable[[bytes], None] | None = None
        self._is_running: bool = False

    # ── Public API ───────────────────────────────────────────────────────

    @staticmethod
    def list_input_devices() -> list[dict[str, Any]]:
        """Enumerate available audio input devices.

        Returns:
            A list of dicts, each containing ``index``, ``name``,
            ``max_input_channels``, and ``default_sample_rate``.
        """
        pa = pyaudio.PyAudio()
        devices: list[dict[str, Any]] = []
        try:
            for i in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(i)
                if info.get("maxInputChannels", 0) > 0:
                    devices.append({
                        "index": i,
                        "name": info["name"],
                        "max_input_channels": info["maxInputChannels"],
                        "default_sample_rate": info["defaultSampleRate"],
                    })
        finally:
            pa.terminate()
        return devices

    def start_stream(self, callback: Callable[[bytes], None]) -> None:
        """Open the microphone and begin streaming chunks to *callback*.

        Each invocation of *callback* receives a ``bytes`` object containing
        exactly one chunk of raw 16-bit signed PCM audio (little-endian,
        mono, at ``SAMPLE_RATE``).

        Args:
            callback: Function called with raw PCM bytes for every chunk.

        Raises:
            RuntimeError: If the stream is already running.
        """
        if self._is_running:
            raise RuntimeError("Audio stream is already running")

        self._callback = callback
        self._pa = pyaudio.PyAudio()

        device_name = "system default"
        if self._device_index is not None:
            info = self._pa.get_device_info_by_index(self._device_index)
            device_name = str(info.get("name", self._device_index))

        logger.info(
            "Opening audio stream — device=%s, rate=%d, chunk=%dms (%d frames)",
            device_name,
            self._sample_rate,
            self._chunk_duration_ms,
            self._frames_per_chunk,
        )

        self._stream = self._pa.open(
            format=_PA_FORMAT,
            channels=_CHANNELS,
            rate=self._sample_rate,
            input=True,
            input_device_index=self._device_index,
            frames_per_buffer=self._frames_per_chunk,
            stream_callback=self._pyaudio_callback,
        )
        self._is_running = True
        self._stream.start_stream()

    def stop_stream(self) -> None:
        """Gracefully close the audio stream and release PyAudio resources."""
        self._is_running = False

        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            except OSError:
                logger.warning("Error closing audio stream (device may have disconnected)")
            self._stream = None

        if self._pa is not None:
            self._pa.terminate()
            self._pa = None

        logger.info("Audio stream stopped")

    @property
    def is_running(self) -> bool:
        """Whether the audio stream is currently active."""
        return self._is_running

    @property
    def frames_per_chunk(self) -> int:
        """Number of audio frames in each chunk."""
        return self._frames_per_chunk

    # ── Internal ─────────────────────────────────────────────────────────

    def _pyaudio_callback(
        self,
        in_data: bytes | None,
        frame_count: int,
        time_info: dict[str, float],
        status_flags: int,
    ) -> tuple[None, int]:
        """PyAudio stream callback — forwards raw PCM to the user callback.

        Args:
            in_data: Raw audio bytes from the input device.
            frame_count: Number of frames in ``in_data``.
            time_info: Dictionary of timing information from PortAudio.
            status_flags: PortAudio status flags.

        Returns:
            Tuple of ``(None, paContinue)`` to keep the stream alive.
        """
        if status_flags:
            logger.warning("PyAudio status flags: %d", status_flags)

        if in_data is not None and self._callback is not None:
            self._callback(in_data)

        return (None, pyaudio.paContinue)
