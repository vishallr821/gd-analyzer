"""Unit tests for vision/face_tracker.py.

These tests validate:
- _compute_head_pose() with synthetic 2D points → HeadPose with finite floats
- process_frame() with a blank frame → returns empty list without raising
- annotate_frame() with empty snapshots → returns frame of same shape
"""

from __future__ import annotations

import numpy as np
import pytest

from vision.face_tracker import FaceTracker
from vision.schemas import FaceSnapshot, HeadPose


@pytest.fixture()
def tracker() -> FaceTracker:
    """Create a FaceTracker instance with default settings."""
    return FaceTracker(
        max_faces=4,
        eye_contact_yaw_threshold=20.0,
        eye_contact_pitch_threshold=15.0,
    )


class TestComputeHeadPose:
    """Tests for FaceTracker._compute_head_pose()."""

    def test_returns_head_pose_with_finite_values(self, tracker: FaceTracker) -> None:
        """Synthetic 6-point face should produce finite yaw/pitch/roll."""
        # Create synthetic landmarks (468 points, only POSE_LANDMARKS matter)
        landmarks: list[tuple[float, float, float]] = [
            (320.0, 240.0, 0.0)
        ] * 468

        # Place the 6 PnP landmarks in roughly face-like positions
        landmarks[1] = (320.0, 200.0, 0.0)     # Nose tip
        landmarks[152] = (320.0, 400.0, -30.0)  # Chin
        landmarks[33] = (260.0, 180.0, -50.0)   # Left eye corner
        landmarks[263] = (380.0, 180.0, -50.0)  # Right eye corner
        landmarks[61] = (280.0, 350.0, -40.0)   # Left mouth
        landmarks[291] = (360.0, 350.0, -40.0)  # Right mouth

        head_pose = tracker._compute_head_pose(landmarks, 640, 480)

        assert isinstance(head_pose, HeadPose)
        assert np.isfinite(head_pose.yaw)
        assert np.isfinite(head_pose.pitch)
        assert np.isfinite(head_pose.roll)


class TestProcessFrame:
    """Tests for FaceTracker.process_frame()."""

    def test_blank_frame_returns_empty_list(self, tracker: FaceTracker) -> None:
        """A blank black frame should return an empty list, not raise."""
        # Don't initialize MediaPipe — _mp_face_mesh is None → early return
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = tracker.process_frame(black_frame, timestamp=0.0)
        assert result == []
        assert isinstance(result, list)

    def test_uninitialized_returns_empty(self, tracker: FaceTracker) -> None:
        """If initialize() hasn't been called, process_frame() returns []."""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = tracker.process_frame(frame, timestamp=1.0)
        assert result == []


class TestAnnotateFrame:
    """Tests for FaceTracker.annotate_frame()."""

    def test_empty_snapshots_preserves_shape(self, tracker: FaceTracker) -> None:
        """With no snapshots, output frame should have same shape as input."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = tracker.annotate_frame(
            frame,
            snapshots=[],
            face_speaker_map={},
            speaker_colors={},
        )
        assert result.shape == frame.shape
        assert result.dtype == frame.dtype

    def test_annotate_does_not_modify_original(self, tracker: FaceTracker) -> None:
        """annotate_frame() should return a copy, not modify the input."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        original = frame.copy()

        snapshot = FaceSnapshot(
            face_id=0,
            bbox=(100, 100, 200, 200),
            head_pose=HeadPose(yaw=0.0, pitch=0.0, roll=0.0),
            mouth_openness=0.0,
            eye_openness_left=0.5,
            eye_openness_right=0.5,
            landmarks=[(0.0, 0.0, 0.0)] * 468,
            timestamp=0.0,
        )

        result = tracker.annotate_frame(
            frame,
            snapshots=[snapshot],
            face_speaker_map={0: "Speaker_A"},
            speaker_colors={"Speaker_A": (255, 0, 0)},
        )

        # Original should be untouched
        np.testing.assert_array_equal(frame, original)
        # But the annotated copy should differ (bounding box drawn)
        assert not np.array_equal(result, original)
