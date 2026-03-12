"""Speaker-face mapper using lip-sync correlation.

Maps MediaPipe ``face_id`` values to audio diarization ``speaker_id``s by
correlating mouth-openness time series (from vision) with audio RMS energy
(from diarization).  The algorithm:

1. Collects ``(timestamp, mouth_openness)`` per face from :class:`FaceSnapshot`.
2. Collects ``(timestamp, audio_rms)`` per speaker from utterance audio segments.
3. Periodically resamples both signals onto a common 10 Hz grid.
4. Computes Pearson correlation for every (face, speaker) pair.
5. Locks a mapping when correlation ≥ ``CORRELATION_THRESHOLD`` for
   ``MIN_CONFIRMATIONS`` consecutive update cycles.

Thread-safety: all mutable state is guarded by ``_lock``.  Methods are
called from Thread 2 (audio energy) and Thread 4 (mouth data / update),
so locking is essential.

All thresholds are defined as class constants read once, or overridden
from ``config/settings.yaml`` via the constructor.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any

import numpy as np

from utils.logger import get_logger
from vision.schemas import FaceSnapshot

logger = get_logger(__name__)


class SpeakerFaceMapper:
    """Maps MediaPipe face IDs to audio speaker IDs via lip-sync correlation.

    Args:
        correlation_threshold: Minimum Pearson *r* to consider a match.
        min_confirmations: Consecutive cycles a pair must exceed threshold
            before the mapping is locked.
        reverify_interval_s: Seconds between re-verification of locked maps.
        max_history: Rolling history length per signal (default 900 ≈ 60 s @15 fps).
    """

    def __init__(
        self,
        correlation_threshold: float = 0.65,
        min_confirmations: int = 3,
        reverify_interval_s: float = 300.0,
        max_history: int = 900,
    ) -> None:
        self._corr_threshold = correlation_threshold
        self._min_confirmations = min_confirmations
        self._reverify_interval = reverify_interval_s
        self._max_history = max_history

        self._lock = threading.Lock()

        # face_id → deque of (timestamp, mouth_openness)
        self._mouth_signals: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=self._max_history),
        )

        # speaker_id → deque of (timestamp, audio_rms)
        self._audio_signals: dict[str, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=self._max_history),
        )

        # Confirmed mapping: face_id → speaker_id
        self._confirmed_map: dict[int, str] = {}
        # Reverse: speaker_id → face_id
        self._reverse_map: dict[str, int] = {}

        # Confirmation counts per (face_id, speaker_id)
        self._confirmation_counts: dict[tuple[int, str], int] = defaultdict(int)

        self._last_reverify: float = 0.0

    # ── Data Feeds ───────────────────────────────────────────────────────

    def add_face_snapshot(self, snapshot: FaceSnapshot) -> None:
        """Record mouth openness from a single frame.

        Called from Thread 4 for every processed frame.

        Args:
            snapshot: The latest face detection snapshot.
        """
        with self._lock:
            self._mouth_signals[snapshot.face_id].append(
                (snapshot.timestamp, snapshot.mouth_openness),
            )

    def add_audio_energy(
        self,
        speaker_id: str,
        timestamp: float,
        rms: float,
    ) -> None:
        """Record audio RMS energy for a speaker at a given time.

        Called from Thread 2 when utterances are produced.

        Args:
            speaker_id: Stable session-level speaker identifier.
            timestamp: Utterance start time (seconds since session start).
            rms: Root-mean-square energy of the audio segment.
        """
        with self._lock:
            self._audio_signals[speaker_id].append((timestamp, rms))

    # ── Correlation Engine ───────────────────────────────────────────────

    def update_mapping(self) -> dict[int, str]:
        """Run correlation analysis and update the speaker-face mapping.

        Called from Thread 4 every few seconds.  Returns the current
        confirmed mapping ``{face_id: speaker_id}``.
        """
        with self._lock:
            now = time.time()

            # Skip if mapping is already locked and re-verify interval not reached
            if (
                self._confirmed_map
                and now - self._last_reverify < self._reverify_interval
            ):
                return dict(self._confirmed_map)

            # Need at least 1 face and 1 speaker with data
            if not self._mouth_signals or not self._audio_signals:
                return dict(self._confirmed_map)

            for speaker_id, audio_data in self._audio_signals.items():
                if len(audio_data) < 10:
                    continue

                best_face_id: int | None = None
                best_correlation: float = 0.0

                for face_id, mouth_data in self._mouth_signals.items():
                    if len(mouth_data) < 10:
                        continue

                    corr = self._compute_correlation(
                        list(audio_data), list(mouth_data),
                    )
                    logger.debug(
                        "Correlation %s ↔ Face_%d: %.3f",
                        speaker_id, face_id, corr,
                    )

                    if corr > best_correlation:
                        best_correlation = corr
                        best_face_id = face_id

                if (
                    best_face_id is not None
                    and best_correlation >= self._corr_threshold
                ):
                    key = (best_face_id, speaker_id)
                    self._confirmation_counts[key] += 1

                    if self._confirmation_counts[key] >= self._min_confirmations:
                        if speaker_id not in self._reverse_map:
                            self._confirmed_map[best_face_id] = speaker_id
                            self._reverse_map[speaker_id] = best_face_id
                            logger.info(
                                "MAPPING LOCKED: Face_%d → %s "
                                "(correlation=%.3f, confirmations=%d)",
                                best_face_id,
                                speaker_id,
                                best_correlation,
                                self._confirmation_counts[key],
                            )

            self._last_reverify = now
            return dict(self._confirmed_map)

    def get_speaker_for_face(self, face_id: int) -> str | None:
        """Return the confirmed speaker_id for a face, or ``None``.

        Args:
            face_id: MediaPipe face index.
        """
        with self._lock:
            return self._confirmed_map.get(face_id)

    def get_mapping_status(self) -> dict[str, Any]:
        """Return current mapping state for debugging / UI display."""
        with self._lock:
            return {
                "confirmed_mappings": dict(self._confirmed_map),
                "faces_tracked": list(self._mouth_signals.keys()),
                "speakers_tracked": list(self._audio_signals.keys()),
                "confirmation_counts": {
                    f"Face_{k[0]}→{k[1]}": v
                    for k, v in self._confirmation_counts.items()
                },
            }

    # ── Internal ─────────────────────────────────────────────────────────

    @staticmethod
    def _compute_correlation(
        audio_data: list[tuple[float, float]],
        mouth_data: list[tuple[float, float]],
    ) -> float:
        """Compute Pearson correlation between audio RMS and mouth openness.

        Aligns by timestamp using ``scipy.interpolate.interp1d`` onto a
        common 10 Hz grid.  Returns ``0.0`` on insufficient overlap or
        any error.

        Args:
            audio_data: ``(timestamp, rms)`` pairs for a speaker.
            mouth_data: ``(timestamp, mouth_openness)`` pairs for a face.

        Returns:
            Pearson *r* clamped to ``[0.0, 1.0]`` (negative = no match).
        """
        try:
            from scipy.interpolate import interp1d
            from scipy.stats import pearsonr

            audio_times = np.array([d[0] for d in audio_data])
            audio_vals = np.array([d[1] for d in audio_data])
            mouth_times = np.array([d[0] for d in mouth_data])
            mouth_vals = np.array([d[1] for d in mouth_data])

            # Common time range
            t_start = max(float(audio_times[0]), float(mouth_times[0]))
            t_end = min(float(audio_times[-1]), float(mouth_times[-1]))

            if t_end - t_start < 3.0:
                return 0.0

            # Resample both onto a common 10 Hz grid
            t_grid = np.arange(t_start, t_end, 0.1)

            f_audio = interp1d(
                audio_times, audio_vals,
                bounds_error=False, fill_value=0.0,
            )
            f_mouth = interp1d(
                mouth_times, mouth_vals,
                bounds_error=False, fill_value=0.0,
            )

            audio_resampled: np.ndarray = f_audio(t_grid)
            mouth_resampled: np.ndarray = f_mouth(t_grid)

            if (
                np.std(audio_resampled) < 1e-6
                or np.std(mouth_resampled) < 1e-6
            ):
                return 0.0

            corr, _ = pearsonr(audio_resampled, mouth_resampled)
            return max(0.0, float(corr))

        except Exception as exc:
            logger.debug("Correlation computation error: %s", exc)
            return 0.0
