"""Per-speaker vision metrics accumulator with nod detection.

Called by Thread 4 on every processed frame after face → speaker mapping
is resolved.  All mutable state is guarded by ``_lock`` for thread
safety.  Nod detection uses ``scipy.signal.find_peaks`` on the pitch
history.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any

import numpy as np

from utils.logger import get_logger
from vision.schemas import FaceSnapshot, VisionMetrics

logger = get_logger(__name__)


class VisionMetricsExtractor:
    """Accumulates per-speaker vision metrics from FaceSnapshot stream.

    Updated by Thread 4 on every processed frame.  Each call to
    :meth:`update` processes a single face/speaker pair.

    Args:
        eye_contact_yaw: Yaw degrees within which eye contact counts.
        eye_contact_pitch: Pitch degrees within which eye contact counts.
        smile_mouth_threshold: Minimum normalised mouth openness for a smile.
        smile_eye_threshold: Minimum normalised eye openness for a smile.
        attention_yaw_limit: Maximum yaw magnitude to count as attentive.
        nod_min_pitch: Minimum pitch-peak height (degrees) for a nod.
        nod_min_distance: Minimum frames between nod peaks.
        nod_min_prominence: Minimum peak prominence for a nod.
    """

    def __init__(
        self,
        eye_contact_yaw: float = 20.0,
        eye_contact_pitch: float = 15.0,
        smile_mouth_threshold: float = 0.12,
        smile_eye_threshold: float = 0.30,
        attention_yaw_limit: float = 35.0,
        nod_min_pitch: float = 8.0,
        nod_min_distance: int = 8,
        nod_min_prominence: float = 5.0,
    ) -> None:
        self._eye_yaw = eye_contact_yaw
        self._eye_pitch = eye_contact_pitch
        self._smile_mouth = smile_mouth_threshold
        self._smile_eye = smile_eye_threshold
        self._attention_yaw = attention_yaw_limit
        self._nod_pitch = nod_min_pitch
        self._nod_distance = nod_min_distance
        self._nod_prominence = nod_min_prominence

        self._lock = threading.Lock()
        self._metrics: dict[str, VisionMetrics] = {}

        # Nod detection state per speaker
        self._pitch_histories: dict[str, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=150),  # ~10 s at 15 fps
        )
        self._last_nod_time: dict[str, float] = {}

    # ── Public API ───────────────────────────────────────────────────────

    def update(
        self,
        snapshot: FaceSnapshot,
        speaker_id: str,
        is_currently_speaking: bool,
    ) -> None:
        """Process one frame's snapshot for a mapped speaker.

        Call from Thread 4 after face → speaker mapping is resolved.

        Args:
            snapshot: Latest face detection data.
            speaker_id: Resolved audio speaker identifier.
            is_currently_speaking: Whether this speaker is currently talking.
        """
        with self._lock:
            if speaker_id not in self._metrics:
                self._metrics[speaker_id] = VisionMetrics(speaker_id=speaker_id)

            m = self._metrics[speaker_id]
            m.frames_analyzed += 1
            m.face_detected_frames += 1

            # Eye contact
            if (
                abs(snapshot.head_pose.yaw) < self._eye_yaw
                and abs(snapshot.head_pose.pitch) < self._eye_pitch
            ):
                m.eye_contact_frames += 1

            # Head stability history
            m.yaw_history.append(snapshot.head_pose.yaw)
            m.pitch_history.append(snapshot.head_pose.pitch)
            if len(m.yaw_history) > 300:
                m.yaw_history.pop(0)
            if len(m.pitch_history) > 300:
                m.pitch_history.pop(0)

            # Smile detection (mouth open + eyes open = smile, not yawn)
            is_smiling = (
                snapshot.mouth_openness > self._smile_mouth
                and snapshot.eye_openness_left > self._smile_eye
                and snapshot.eye_openness_right > self._smile_eye
            )
            if is_smiling:
                m.smile_frames += 1

            # Attention (face oriented toward group centre)
            if abs(snapshot.head_pose.yaw) < self._attention_yaw:
                m.attention_frames += 1

            # Nod detection (only when NOT speaking — active listening)
            if not is_currently_speaking:
                self._detect_nod(speaker_id, snapshot, m)

    def get_metrics(self, speaker_id: str) -> VisionMetrics | None:
        """Return metrics for a specific speaker, or ``None``."""
        with self._lock:
            return self._metrics.get(speaker_id)

    def get_all_metrics(self) -> dict[str, VisionMetrics]:
        """Return a shallow copy of all per-speaker metrics."""
        with self._lock:
            return dict(self._metrics)

    def rename_speaker(self, old_id: str, new_id: str) -> None:
        """Transfer all metrics and history from old_id to new_id.
        
        Useful when a 'Face_0' is confirmed as 'Speaker_A'.
        """
        with self._lock:
            if old_id not in self._metrics or old_id == new_id:
                return
            
            # If new_id already exists, merge them (simple summations)
            if new_id in self._metrics:
                m_old = self._metrics.pop(old_id)
                m_new = self._metrics[new_id]
                m_new.frames_analyzed += m_old.frames_analyzed
                m_new.face_detected_frames += m_old.face_detected_frames
                m_new.eye_contact_frames += m_old.eye_contact_frames
                m_new.smile_frames += m_old.smile_frames
                m_new.attention_frames += m_old.attention_frames
                m_new.nod_count += m_old.nod_count
                # History lists are harder to merge perfectly, we'll just keep the new ones
                # or extend them if they fit.
                m_new.yaw_history = (m_old.yaw_history + m_new.yaw_history)[-300:]
                m_new.pitch_history = (m_old.pitch_history + m_new.pitch_history)[-300:]
            else:
                self._metrics[new_id] = self._metrics.pop(old_id)
                self._metrics[new_id].speaker_id = new_id
            
            # Also transfer pitch history for nod detection
            if old_id in self._pitch_histories:
                self._pitch_histories[new_id].extend(self._pitch_histories.pop(old_id))
            
            if old_id in self._last_nod_time:
                self._last_nod_time[new_id] = max(
                    self._last_nod_time.get(new_id, 0.0),
                    self._last_nod_time.pop(old_id)
                )

    # ── Internal ─────────────────────────────────────────────────────────

    def _detect_nod(
        self,
        speaker_id: str,
        snapshot: FaceSnapshot,
        metrics: VisionMetrics,
    ) -> None:
        """Detect nodding via ``scipy.signal.find_peaks`` on pitch history.

        A nod is a pitch peak ≥ ``nod_min_pitch`` degrees with sufficient
        prominence, occurring at least 0.5 s after the previous nod.

        Args:
            speaker_id: Speaker being analysed.
            snapshot: Current frame's face data.
            metrics: VisionMetrics being accumulated.
        """
        from scipy.signal import find_peaks

        self._pitch_histories[speaker_id].append(
            (snapshot.timestamp, snapshot.head_pose.pitch),
        )

        history = list(self._pitch_histories[speaker_id])
        if len(history) < 30:  # need ~2 s of data
            return

        pitches = np.array([h[1] for h in history])
        times = np.array([h[0] for h in history])

        peaks, _ = find_peaks(
            pitches,
            height=self._nod_pitch,
            distance=self._nod_distance,
            prominence=self._nod_prominence,
        )

        if len(peaks) > 0:
            last_peak_time = float(times[peaks[-1]])
            last_nod = self._last_nod_time.get(speaker_id, 0.0)

            if last_peak_time > last_nod + 0.5:
                metrics.nod_count += 1
                self._last_nod_time[speaker_id] = last_peak_time
                logger.debug("Nod detected for %s", speaker_id)
