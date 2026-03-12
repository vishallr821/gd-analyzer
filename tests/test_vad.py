"""Tests for core.vad — frame validation and filtering logic."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from core.vad import VoiceActivityDetector

# Constants for test calculations
_BYTES_PER_SAMPLE = 2
_SAMPLE_RATE = 16000
_DURATION_MS = 30


def _expected_frame_bytes(sample_rate: int, duration_ms: int) -> int:
    """Calculate the expected byte length for a given sample rate and duration."""
    return int(sample_rate * duration_ms / 1000) * _BYTES_PER_SAMPLE


class TestValidateFrame:
    """Tests for VoiceActivityDetector.validate_frame()."""

    def test_correct_size_passes_through(self) -> None:
        """A frame with the exact expected length is returned unchanged."""
        expected_len = _expected_frame_bytes(_SAMPLE_RATE, _DURATION_MS)
        frame = b"\x00" * expected_len

        result = VoiceActivityDetector.validate_frame(frame, _SAMPLE_RATE, _DURATION_MS)

        assert result == frame
        assert len(result) == expected_len

    def test_short_frame_is_zero_padded(self) -> None:
        """A frame shorter than expected is padded with silence (zero bytes)."""
        expected_len = _expected_frame_bytes(_SAMPLE_RATE, _DURATION_MS)
        short_frame = b"\x01\x02" * 10  # 20 bytes — way too short

        result = VoiceActivityDetector.validate_frame(
            short_frame, _SAMPLE_RATE, _DURATION_MS
        )

        assert len(result) == expected_len
        # Original bytes preserved at the start
        assert result[:20] == short_frame
        # Remainder is zero-padded
        assert result[20:] == b"\x00" * (expected_len - 20)

    def test_long_frame_is_truncated(self) -> None:
        """A frame longer than expected is truncated to the correct length."""
        expected_len = _expected_frame_bytes(_SAMPLE_RATE, _DURATION_MS)
        long_frame = b"\xff" * (expected_len + 100)

        result = VoiceActivityDetector.validate_frame(
            long_frame, _SAMPLE_RATE, _DURATION_MS
        )

        assert len(result) == expected_len
        assert result == b"\xff" * expected_len

    def test_all_valid_durations(self) -> None:
        """validate_frame accepts 10, 20, and 30 ms durations."""
        for dur_ms in (10, 20, 30):
            expected_len = _expected_frame_bytes(_SAMPLE_RATE, dur_ms)
            frame = b"\x00" * expected_len

            result = VoiceActivityDetector.validate_frame(frame, _SAMPLE_RATE, dur_ms)
            assert len(result) == expected_len

    def test_invalid_duration_raises(self) -> None:
        """validate_frame rejects durations other than 10, 20, or 30 ms."""
        with pytest.raises(ValueError, match="must be one of"):
            VoiceActivityDetector.validate_frame(b"\x00" * 100, _SAMPLE_RATE, 25)

    def test_different_sample_rates(self) -> None:
        """validate_frame works correctly for all WebRTC-supported sample rates."""
        for rate in (8000, 16000, 32000, 48000):
            expected_len = _expected_frame_bytes(rate, _DURATION_MS)
            frame = b"\x00" * expected_len

            result = VoiceActivityDetector.validate_frame(frame, rate, _DURATION_MS)
            assert len(result) == expected_len


class TestConstructor:
    """Tests for VoiceActivityDetector construction."""

    def test_valid_aggressiveness(self) -> None:
        """Constructor accepts aggressiveness values 0–3."""
        for level in range(4):
            vad = VoiceActivityDetector(aggressiveness=level)
            assert vad._aggressiveness == level

    def test_invalid_aggressiveness_raises(self) -> None:
        """Constructor rejects aggressiveness outside 0–3."""
        with pytest.raises(ValueError, match="aggressiveness must be"):
            VoiceActivityDetector(aggressiveness=5)

        with pytest.raises(ValueError, match="aggressiveness must be"):
            VoiceActivityDetector(aggressiveness=-1)


class TestFilterSpeechFrames:
    """Tests for filter_speech_frames using mocked VAD decisions."""

    def test_filters_only_speech_frames(self) -> None:
        """Only frames classified as speech are returned."""
        vad = VoiceActivityDetector(aggressiveness=2)
        frame_size = _expected_frame_bytes(_SAMPLE_RATE, _DURATION_MS)

        frames = [
            b"\x00" * frame_size,  # silence
            b"\x01" * frame_size,  # "speech"
            b"\x00" * frame_size,  # silence
            b"\x02" * frame_size,  # "speech"
        ]

        # Mock the underlying VAD to classify non-zero first byte as speech
        with patch.object(
            vad, "is_speech", side_effect=[False, True, False, True]
        ):
            result = vad.filter_speech_frames(frames, _SAMPLE_RATE)

        assert len(result) == 2
        assert result[0] == frames[1]
        assert result[1] == frames[3]

    def test_empty_frames_returns_empty(self) -> None:
        """Empty input returns empty output."""
        vad = VoiceActivityDetector(aggressiveness=2)
        result = vad.filter_speech_frames([], _SAMPLE_RATE)
        assert result == []

    def test_all_speech(self) -> None:
        """When all frames are speech, all are returned."""
        vad = VoiceActivityDetector(aggressiveness=2)
        frame_size = _expected_frame_bytes(_SAMPLE_RATE, _DURATION_MS)
        frames = [b"\x01" * frame_size] * 3

        with patch.object(vad, "is_speech", return_value=True):
            result = vad.filter_speech_frames(frames, _SAMPLE_RATE)

        assert len(result) == 3

    def test_no_speech(self) -> None:
        """When no frames are speech, empty list is returned."""
        vad = VoiceActivityDetector(aggressiveness=2)
        frame_size = _expected_frame_bytes(_SAMPLE_RATE, _DURATION_MS)
        frames = [b"\x00" * frame_size] * 3

        with patch.object(vad, "is_speech", return_value=False):
            result = vad.filter_speech_frames(frames, _SAMPLE_RATE)

        assert len(result) == 0
