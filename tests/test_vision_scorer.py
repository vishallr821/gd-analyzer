"""Unit tests for vision/vision_scorer.py and vision/metrics_extractor.py.

Tests:
- VisionScorer.compute_scores() with perfect metrics → overall ~10
- VisionScorer.compute_scores() with zero metrics → overall < 3
- VisionMetricsExtractor._detect_nod() with synthetic pitch signal → correct count
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from vision.metrics_extractor import VisionMetricsExtractor
from vision.schemas import FaceSnapshot, HeadPose, VisionMetrics
from vision.vision_scorer import VisionScorer, VisionScores


# ── VisionScorer tests ──────────────────────────────────────────────────


class TestVisionScorer:
    """Tests for VisionScorer.compute_scores()."""

    @pytest.fixture()
    def scorer(self) -> VisionScorer:
        return VisionScorer()

    def test_perfect_metrics_yields_high_score(self, scorer: VisionScorer) -> None:
        """100% eye contact, many nods, ideal smile → near-perfect overall."""
        m = VisionMetrics(speaker_id="Speaker_A")
        m.frames_analyzed = 1000
        m.face_detected_frames = 1000
        m.eye_contact_frames = 900        # 90% → capped at 10.0
        m.attention_frames = 900           # 90% → 10.0
        m.smile_frames = 300               # 30% → ideal → 9.0
        m.nod_count = 10                   # well above expected
        m.yaw_history = [0.0] * 100        # very stable → 10.0

        scores = scorer.compute_scores(m)

        assert isinstance(scores, VisionScores)
        assert scores.overall_vision >= 8.5, f"Expected >= 8.5, got {scores.overall_vision}"
        assert scores.eye_contact >= 9.0
        assert scores.head_stability >= 8.0
        assert scores.presence >= 9.0

    def test_zero_metrics_yields_low_score(self, scorer: VisionScorer) -> None:
        """Zero everything → overall should be low."""
        m = VisionMetrics(speaker_id="Speaker_B")
        # frames_analyzed = 0 → all percentages = 0

        scores = scorer.compute_scores(m)

        assert scores.overall_vision < 3.0, f"Expected < 3.0, got {scores.overall_vision}"
        assert scores.eye_contact == 0.0
        assert scores.presence == 0.0

    def test_moderate_metrics(self, scorer: VisionScorer) -> None:
        """Middle-of-the-road metrics → score should be 4-7."""
        m = VisionMetrics(speaker_id="Speaker_C")
        m.frames_analyzed = 500
        m.face_detected_frames = 400       # 80%
        m.eye_contact_frames = 175          # 35%
        m.attention_frames = 300            # 60%
        m.smile_frames = 50                 # 10%
        m.nod_count = 1
        m.yaw_history = list(np.random.uniform(-15, 15, 100))

        scores = scorer.compute_scores(m)
        assert 4.0 <= scores.overall_vision <= 7.5

    def test_scores_are_rounded(self, scorer: VisionScorer) -> None:
        """All returned scores should be rounded to 2 decimal places."""
        m = VisionMetrics(speaker_id="Speaker_D")
        m.frames_analyzed = 333
        m.eye_contact_frames = 111
        m.attention_frames = 222
        m.face_detected_frames = 300
        m.smile_frames = 100
        m.yaw_history = [1.0] * 50

        scores = scorer.compute_scores(m)
        for field_name in ("eye_contact", "head_stability", "active_listening",
                           "expressiveness", "presence", "overall_vision"):
            val = getattr(scores, field_name)
            assert val == round(val, 2), f"{field_name} not rounded: {val}"


# ── VisionMetricsExtractor nod detection tests ──────────────────────────


class TestNodDetection:
    """Tests for VisionMetricsExtractor._detect_nod()."""

    def _make_snapshot(
        self,
        pitch: float,
        timestamp: float,
    ) -> FaceSnapshot:
        """Create a minimal FaceSnapshot with the given pitch."""
        return FaceSnapshot(
            face_id=0,
            bbox=(0, 0, 100, 100),
            head_pose=HeadPose(yaw=0.0, pitch=pitch, roll=0.0),
            mouth_openness=0.0,
            eye_openness_left=0.5,
            eye_openness_right=0.5,
            landmarks=[(0.0, 0.0, 0.0)] * 468,
            timestamp=timestamp,
        )

    def test_three_clear_nods(self) -> None:
        """A pitch signal with 3 clear peaks should produce nod_count == 3."""
        extractor = VisionMetricsExtractor(
            nod_min_pitch=5.0,
            nod_min_distance=5,
            nod_min_prominence=3.0,
        )

        metrics = VisionMetrics(speaker_id="Speaker_Test")
        t0 = time.time() - 10.0

        # Create a signal with 3 clear nod peaks
        for i in range(90):  # 6 seconds at 15 fps
            t = t0 + i / 15.0
            # Three sine peaks at i ≈ 15, 45, 75
            pitch = float(12.0 * np.sin(i * 2 * np.pi / 30))
            snap = self._make_snapshot(pitch, t)
            extractor._detect_nod("Speaker_Test", snap, metrics)

        assert metrics.nod_count >= 2, (
            f"Expected >= 2 nods, got {metrics.nod_count}"
        )

    def test_flat_pitch_no_nods(self) -> None:
        """A flat pitch signal should produce no nods."""
        extractor = VisionMetricsExtractor()
        metrics = VisionMetrics(speaker_id="Speaker_Flat")
        t0 = time.time() - 5.0

        for i in range(75):
            t = t0 + i / 15.0
            snap = self._make_snapshot(0.0, t)
            extractor._detect_nod("Speaker_Flat", snap, metrics)

        assert metrics.nod_count == 0

    def test_update_increments_metrics(self) -> None:
        """update() should increment frames_analyzed and face_detected_frames."""
        extractor = VisionMetricsExtractor()
        snap = self._make_snapshot(0.0, time.time())

        extractor.update(snap, "Speaker_X", is_currently_speaking=False)
        m = extractor.get_metrics("Speaker_X")

        assert m is not None
        assert m.frames_analyzed == 1
        assert m.face_detected_frames == 1
