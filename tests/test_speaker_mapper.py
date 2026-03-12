"""Unit tests for vision/speaker_mapper.py.

Tests:
- _compute_correlation() with identical series → ~1.0
- _compute_correlation() with unrelated series → < 0.3
- _compute_correlation() with insufficient data (<3s overlap) → 0.0
- update_mapping() with synthetic data for 2 faces / 2 speakers → correct assignment
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from vision.speaker_mapper import SpeakerFaceMapper
from vision.schemas import FaceSnapshot, HeadPose


@pytest.fixture()
def mapper() -> SpeakerFaceMapper:
    """Create a SpeakerFaceMapper with low thresholds for fast testing."""
    return SpeakerFaceMapper(
        correlation_threshold=0.5,
        min_confirmations=2,
        reverify_interval_s=0.0,  # always re-verify
        max_history=500,
    )


# ── _compute_correlation tests ───────────────────────────────────────────


class TestComputeCorrelation:
    """Tests for SpeakerFaceMapper._compute_correlation()."""

    def test_identical_series_returns_near_one(self) -> None:
        """Two identical time series should have correlation ~1.0."""
        t0 = 1000.0
        # 5 seconds of data at 10 Hz
        data = [(t0 + i * 0.1, np.sin(i * 0.3) * 0.5 + 0.5) for i in range(50)]
        corr = SpeakerFaceMapper._compute_correlation(data, data)
        assert corr >= 0.95, f"Expected ~1.0, got {corr:.3f}"

    def test_unrelated_series_returns_low(self) -> None:
        """Two unrelated series should have low correlation."""
        t0 = 1000.0
        np.random.seed(42)
        audio = [(t0 + i * 0.1, np.random.random()) for i in range(80)]
        np.random.seed(99)
        mouth = [(t0 + i * 0.1, np.random.random()) for i in range(80)]
        corr = SpeakerFaceMapper._compute_correlation(audio, mouth)
        assert corr < 0.3, f"Expected < 0.3, got {corr:.3f}"

    def test_insufficient_overlap_returns_zero(self) -> None:
        """Less than 3 seconds of overlapping data should return 0.0."""
        # Audio: t=0..2, Mouth: t=10..12 → no overlap
        audio = [(i * 0.1, 0.5) for i in range(20)]
        mouth = [(10.0 + i * 0.1, 0.5) for i in range(20)]
        corr = SpeakerFaceMapper._compute_correlation(audio, mouth)
        assert corr == 0.0

    def test_short_overlap_below_threshold(self) -> None:
        """2 seconds of overlap (below 3s minimum) → 0.0."""
        t0 = 100.0
        audio = [(t0 + i * 0.1, 0.5) for i in range(40)]       # t=100..104
        mouth = [(t0 + 2.5 + i * 0.1, 0.5) for i in range(20)]  # t=102.5..104.5
        # Overlap = 104 - 102.5 = 1.5s < 3.0
        corr = SpeakerFaceMapper._compute_correlation(audio, mouth)
        assert corr == 0.0


# ── update_mapping tests ────────────────────────────────────────────────


class TestUpdateMapping:
    """Tests for SpeakerFaceMapper.update_mapping()."""

    def _make_snapshot(
        self,
        face_id: int,
        mouth_openness: float,
        timestamp: float,
    ) -> FaceSnapshot:
        """Helper to create a minimal FaceSnapshot."""
        return FaceSnapshot(
            face_id=face_id,
            bbox=(0, 0, 100, 100),
            head_pose=HeadPose(yaw=0.0, pitch=0.0, roll=0.0),
            mouth_openness=mouth_openness,
            eye_openness_left=0.5,
            eye_openness_right=0.5,
            landmarks=[(0.0, 0.0, 0.0)] * 468,
            timestamp=timestamp,
        )

    def test_correct_face_assigned_to_correct_speaker(
        self, mapper: SpeakerFaceMapper,
    ) -> None:
        """With correlated signals, each face maps to the correct speaker."""
        t0 = time.time() - 10.0  # 10 seconds ago

        # Simulate: Face_0 speaks when Speaker_A speaks (high mouth + high RMS)
        # Face_1 speaks when Speaker_B speaks (different timing)
        for i in range(80):  # 8 seconds at 10 Hz
            t = t0 + i * 0.1

            # Speaker_A active during first half-cycles (sin > 0)
            a_energy = max(0.0, np.sin(i * 0.15))
            # Speaker_B active during second half-cycles (cos > 0)
            b_energy = max(0.0, np.cos(i * 0.15))

            # Face_0 mouth matches Speaker_A
            face0 = self._make_snapshot(0, float(a_energy), t)
            mapper.add_face_snapshot(face0)

            # Face_1 mouth matches Speaker_B
            face1 = self._make_snapshot(1, float(b_energy), t)
            mapper.add_face_snapshot(face1)

            # Audio energy
            mapper.add_audio_energy("Speaker_A", t, float(a_energy))
            mapper.add_audio_energy("Speaker_B", t, float(b_energy))

        # Run mapping multiple times to exceed min_confirmations (2)
        for _ in range(3):
            result = mapper.update_mapping()

        # Face_0 should map to Speaker_A, Face_1 to Speaker_B
        assert result.get(0) == "Speaker_A", f"Expected Face 0 → Speaker_A, got {result}"
        assert result.get(1) == "Speaker_B", f"Expected Face 1 → Speaker_B, got {result}"

    def test_no_mapping_with_insufficient_data(
        self, mapper: SpeakerFaceMapper,
    ) -> None:
        """With < 10 data points, no mapping should be produced."""
        t0 = time.time()
        for i in range(5):  # Only 5 points
            t = t0 + i * 0.1
            snap = self._make_snapshot(0, 0.5, t)
            mapper.add_face_snapshot(snap)
            mapper.add_audio_energy("Speaker_A", t, 0.5)

        result = mapper.update_mapping()
        assert len(result) == 0

    def test_get_speaker_for_face_returns_none_initially(
        self, mapper: SpeakerFaceMapper,
    ) -> None:
        """Before any mapping, get_speaker_for_face returns None."""
        assert mapper.get_speaker_for_face(0) is None
        assert mapper.get_speaker_for_face(99) is None

    def test_mapping_status_structure(
        self, mapper: SpeakerFaceMapper,
    ) -> None:
        """get_mapping_status should return the expected dict structure."""
        status = mapper.get_mapping_status()
        assert "confirmed_mappings" in status
        assert "faces_tracked" in status
        assert "speakers_tracked" in status
        assert "confirmation_counts" in status
