"""Audio utility functions — resampling, format conversion, and chunk helpers."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def resample_audio(
    audio: npt.NDArray[np.float32],
    original_rate: int,
    target_rate: int,
) -> npt.NDArray[np.float32]:
    """Resample an audio array from one sample rate to another.

    Args:
        audio: Input audio samples as a 1-D float32 array.
        original_rate: Original sample rate in Hz.
        target_rate: Desired sample rate in Hz.

    Returns:
        Resampled audio array.

    Raises:
        NotImplementedError: Scaffold only — implementation pending.
    """
    raise NotImplementedError("resample_audio is not yet implemented")


def pcm16_to_float32(pcm_bytes: bytes) -> npt.NDArray[np.float32]:
    """Convert raw 16-bit PCM bytes to a float32 numpy array in [-1.0, 1.0].

    Args:
        pcm_bytes: Raw PCM audio bytes (16-bit signed, little-endian).

    Returns:
        Normalised float32 numpy array.

    Raises:
        NotImplementedError: Scaffold only — implementation pending.
    """
    raise NotImplementedError("pcm16_to_float32 is not yet implemented")


def float32_to_pcm16(audio: npt.NDArray[np.float32]) -> bytes:
    """Convert a float32 audio array to raw 16-bit PCM bytes.

    Args:
        audio: Audio samples in [-1.0, 1.0].

    Returns:
        Raw PCM bytes.

    Raises:
        NotImplementedError: Scaffold only — implementation pending.
    """
    raise NotImplementedError("float32_to_pcm16 is not yet implemented")


def chunk_audio(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    chunk_duration_ms: int,
) -> list[npt.NDArray[np.float32]]:
    """Split audio into fixed-duration chunks.

    Args:
        audio: Input audio array.
        sample_rate: Sample rate in Hz.
        chunk_duration_ms: Duration of each chunk in milliseconds.

    Returns:
        List of audio chunk arrays.

    Raises:
        NotImplementedError: Scaffold only — implementation pending.
    """
    raise NotImplementedError("chunk_audio is not yet implemented")
