"""WebRTC Voice Activity Detection wrapper."""

from __future__ import annotations

import webrtcvad

from utils.logger import get_logger

logger = get_logger(__name__)

# WebRTC VAD only accepts frames of exactly 10, 20, or 30 ms.
_VALID_FRAME_DURATIONS_MS = frozenset({10, 20, 30})
_BYTES_PER_SAMPLE = 2  # 16-bit PCM = 2 bytes per sample


class VoiceActivityDetector:
    """Detects voice activity in raw PCM audio frames using WebRTC VAD.

    The detector operates on raw 16-bit signed PCM bytes (little-endian, mono).
    Frames **must** be exactly 10 ms, 20 ms, or 30 ms of audio at the given
    sample rate.  Use :meth:`validate_frame` to pad or truncate before calling
    :meth:`is_speech`.

    Args:
        aggressiveness: VAD aggressiveness mode (0–3).
            Higher values are more aggressive at filtering out non-speech.
    """

    def __init__(self, aggressiveness: int = 2) -> None:
        if not 0 <= aggressiveness <= 3:
            raise ValueError(f"aggressiveness must be 0–3, got {aggressiveness}")

        self._aggressiveness: int = aggressiveness
        self._vad: webrtcvad.Vad = webrtcvad.Vad(aggressiveness)

    # ── Public API ───────────────────────────────────────────────────────

    @staticmethod
    def validate_frame(
        frame: bytes,
        sample_rate: int,
        duration_ms: int,
    ) -> bytes:
        """Validate and normalise a PCM frame to the exact required length.

        If the frame is shorter than expected it is zero-padded (silence).
        If longer it is truncated.

        Args:
            frame: Raw 16-bit PCM bytes.
            sample_rate: Audio sample rate in Hz.
            duration_ms: Target frame duration in milliseconds
                (must be 10, 20, or 30).

        Returns:
            A ``bytes`` object of exactly the expected length for the given
            *sample_rate* and *duration_ms*.

        Raises:
            ValueError: If *duration_ms* is not one of 10, 20, or 30.
        """
        if duration_ms not in _VALID_FRAME_DURATIONS_MS:
            raise ValueError(
                f"duration_ms must be one of {sorted(_VALID_FRAME_DURATIONS_MS)}, "
                f"got {duration_ms}"
            )

        expected_samples = int(sample_rate * duration_ms / 1000)
        expected_bytes = expected_samples * _BYTES_PER_SAMPLE

        if len(frame) == expected_bytes:
            return frame

        if len(frame) < expected_bytes:
            # Zero-pad (silence) to reach the expected length
            return frame + b"\x00" * (expected_bytes - len(frame))

        # Truncate to expected length
        return frame[:expected_bytes]

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        """Determine whether a PCM audio frame contains speech.

        Args:
            frame: Raw 16-bit PCM bytes.  Must be exactly 10, 20, or 30 ms
                at *sample_rate*.
            sample_rate: Audio sample rate in Hz (typically 8000, 16000,
                32000, or 48000).

        Returns:
            ``True`` if the frame is classified as speech.
        """
        return self._vad.is_speech(frame, sample_rate)

    def filter_speech_frames(
        self,
        frames: list[bytes],
        sample_rate: int,
    ) -> list[bytes]:
        """Return only the frames classified as containing speech.

        Args:
            frames: List of raw PCM byte frames.
            sample_rate: Audio sample rate in Hz.

        Returns:
            A filtered list containing only speech frames.
        """
        return [f for f in frames if self.is_speech(f, sample_rate)]
