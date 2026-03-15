"""Vision data models for face tracking and non-verbal behavior analysis.

All dataclasses here are used by Thread 4 (vision) and are designed to be
written under the existing ``threading.Lock`` in the SessionOrchestrator.
"""

from __future__ import annotations

import dataclasses
from dataclasses import field

import numpy as np


@dataclasses.dataclass(frozen=True, slots=True)
class HeadPose:
    """Euler angles describing head orientation in degrees.

    Attributes:
        yaw: Left(−) / right(+) rotation. ``0`` = facing forward.
        pitch: Down(−) / up(+) rotation. ``0`` = level.
        roll: Head tilt in degrees.
    """

    yaw: float
    pitch: float
    roll: float


@dataclasses.dataclass(slots=True)
class FaceSnapshot:
    """Single-frame data for one detected face.

    ``face_id`` is the index assigned by MediaPipe's tracking and is
    stable across consecutive frames.

    Attributes:
        face_id: Tracker-assigned face index.
        bbox: Bounding box ``(x, y, w, h)`` in pixels.
        head_pose: Euler angles for the face.
        mouth_openness: Normalised mouth opening ratio ``[0.0, 1.0]``.
        eye_openness_left: Normalised left-eye opening ``[0.0, 1.0]``.
        eye_openness_right: Normalised right-eye opening ``[0.0, 1.0]``.
        landmarks: 468 MediaPipe landmarks as ``(x, y, z)`` in pixel space.
        timestamp: ``time.time()`` when the frame was captured.
    """

    face_id: int
    bbox: tuple[int, int, int, int]
    head_pose: HeadPose
    mouth_openness: float
    eye_openness_left: float
    eye_openness_right: float
    landmarks: list[tuple[float, float, float]]
    timestamp: float
    mouth_open_ratio: float = 0.0
    is_speaking: bool = False
    speaker_id: str | None = None
    display_name: str | None = None


@dataclasses.dataclass
class VisionMetrics:
    """Accumulated per-speaker vision metrics for the full session.

    Updated continuously by Thread 4.  All computed properties degrade
    gracefully when ``frames_analyzed == 0``.

    Attributes:
        speaker_id: Stable session-level speaker identifier.
        frames_analyzed: Total frames processed for this speaker.
        eye_contact_frames: Frames with gaze directed at camera / group.
        yaw_history: Rolling yaw values for head-stability computation.
        pitch_history: Rolling pitch values.
        nod_count: Detected head-nod events.
        pitch_history_for_nods: ``(timestamp, pitch)`` pairs for nod detection.
        smile_frames: Frames where a smile was detected.
        attention_frames: Frames with face oriented toward the group.
        face_detected_frames: Frames where this speaker's face was visible.
    """

    speaker_id: str
    frames_analyzed: int = 0

    # ── Eye contact ──────────────────────────────────────────────────────
    eye_contact_frames: int = 0

    @property
    def eye_contact_pct(self) -> float:
        """Percentage of analysed frames with eye contact."""
        if self.frames_analyzed == 0:
            return 0.0
        return (self.eye_contact_frames / self.frames_analyzed) * 100.0

    # ── Head stability ───────────────────────────────────────────────────
    yaw_history: list[float] = field(default_factory=list)
    pitch_history: list[float] = field(default_factory=list)

    @property
    def head_stability_score(self) -> float:
        """Head stability on a 1–10 scale (lower std → higher score).

        Uses the last 300 yaw samples (~10 s at 30 fps).
        Returns ``5.0`` when insufficient data is available.
        """
        if len(self.yaw_history) < 10:
            return 5.0
        std = float(np.std(self.yaw_history[-300:]))
        if std < 5:
            return 10.0
        if std < 10:
            return 8.0
        if std < 20:
            return 6.0
        if std < 30:
            return 4.0
        return 2.0

    # ── Nodding ──────────────────────────────────────────────────────────
    nod_count: int = 0
    pitch_history_for_nods: list[tuple[float, float]] = field(
        default_factory=list,
    )

    # ── Expression ───────────────────────────────────────────────────────
    smile_frames: int = 0

    @property
    def smile_pct(self) -> float:
        """Percentage of analysed frames with a smile detected."""
        if self.frames_analyzed == 0:
            return 0.0
        return (self.smile_frames / self.frames_analyzed) * 100.0

    # ── Attention ────────────────────────────────────────────────────────
    attention_frames: int = 0

    @property
    def attention_pct(self) -> float:
        """Percentage of frames where face was oriented toward the group."""
        if self.frames_analyzed == 0:
            return 0.0
        return (self.attention_frames / self.frames_analyzed) * 100.0

    # ── Presence ─────────────────────────────────────────────────────────
    face_detected_frames: int = 0

    @property
    def presence_pct(self) -> float:
        """Percentage of total session frames where the face was detected."""
        if self.frames_analyzed == 0:
            return 0.0
        return (self.face_detected_frames / self.frames_analyzed) * 100.0
