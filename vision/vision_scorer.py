"""Convert raw VisionMetrics into normalised 0-10 scores.

Thread-safe and stateless — :meth:`compute_scores` can be called from
any thread.  All scoring weights and thresholds are configurable via
constructor arguments (sourced from ``config/settings.yaml``).
"""

from __future__ import annotations

import dataclasses

from vision.schemas import VisionMetrics


@dataclasses.dataclass(frozen=True, slots=True)
class VisionScores:
    """Normalised 0-10 scores derived from raw :class:`VisionMetrics`.

    Attributes:
        speaker_id: Speaker this score belongs to.
        eye_contact: Eye contact score (0-10).
        head_stability: Head steadiness score (0-10).
        active_listening: Combined nod + attention score (0-10).
        expressiveness: Facial expression score (0-10).
        presence: Face-visibility score (0-10).
        overall_vision: Weighted composite score (0-10).
    """

    speaker_id: str
    eye_contact: float
    head_stability: float
    active_listening: float
    expressiveness: float
    presence: float
    overall_vision: float


class VisionScorer:
    """Converts raw :class:`VisionMetrics` into normalised 0-10 scores.

    All scaling factors and weights are set via the constructor so that
    no magic numbers appear in the scoring logic.

    Args:
        eye_contact_max_pct: Eye-contact % that yields a perfect 10.
        attention_max_pct: Attention % that yields a perfect 10.
        presence_max_pct: Presence % that yields a perfect 10.
        nods_per_30s: Expected nod rate per 30 s of listening.
        weight_eye: Composite weight for eye contact.
        weight_stability: Composite weight for head stability.
        weight_listening: Composite weight for active listening.
        weight_expression: Composite weight for expressiveness.
        weight_presence: Composite weight for presence.
        fps: Vision frames per second (used for nod-rate calculation).
    """

    def __init__(
        self,
        eye_contact_max_pct: float = 70.0,
        attention_max_pct: float = 80.0,
        presence_max_pct: float = 90.0,
        nods_per_30s: float = 1.0,
        weight_eye: float = 0.30,
        weight_stability: float = 0.20,
        weight_listening: float = 0.25,
        weight_expression: float = 0.15,
        weight_presence: float = 0.10,
        fps: int = 15,
    ) -> None:
        self._eye_max = eye_contact_max_pct
        self._att_max = attention_max_pct
        self._pres_max = presence_max_pct
        self._nods_per_30s = nods_per_30s
        self._w_eye = weight_eye
        self._w_stab = weight_stability
        self._w_listen = weight_listening
        self._w_expr = weight_expression
        self._w_pres = weight_presence
        self._fps = fps

    def compute_scores(self, metrics: VisionMetrics) -> VisionScores:
        """Compute normalised 0-10 scores from raw vision metrics.

        Args:
            metrics: Accumulated per-speaker vision metrics.

        Returns:
            Frozen :class:`VisionScores` with all scores rounded to 2 dp.
        """
        # ── Eye contact: linear scale, max_pct → 10 ──────────────────────
        eye_contact = min(metrics.eye_contact_pct / self._eye_max, 1.0) * 10.0

        # ── Head stability: from VisionMetrics property ──────────────────
        head_stability = metrics.head_stability_score

        # ── Active listening: nods (40%) + attention direction (60%) ──────
        expected_nods = max(
            metrics.frames_analyzed / (self._fps * 30) * self._nods_per_30s,
            1.0,
        )
        nod_score = min(metrics.nod_count / expected_nods, 1.0) * 4.0
        attention_score = min(metrics.attention_pct / self._att_max, 1.0) * 6.0
        active_listening = nod_score + attention_score

        # ── Expressiveness: smile % (20-40% ideal) ───────────────────────
        smile_pct = metrics.smile_pct
        if 20.0 <= smile_pct <= 40.0:
            expressiveness = 9.0
        elif smile_pct < 10.0:
            expressiveness = 5.0
        elif smile_pct > 60.0:
            expressiveness = 6.0
        else:
            expressiveness = 7.0

        # ── Presence: face visible throughout ────────────────────────────
        presence = min(metrics.presence_pct / self._pres_max, 1.0) * 10.0

        # ── Weighted composite ───────────────────────────────────────────
        overall = (
            eye_contact * self._w_eye
            + head_stability * self._w_stab
            + active_listening * self._w_listen
            + expressiveness * self._w_expr
            + presence * self._w_pres
        )

        return VisionScores(
            speaker_id=metrics.speaker_id,
            eye_contact=round(eye_contact, 2),
            head_stability=round(head_stability, 2),
            active_listening=round(active_listening, 2),
            expressiveness=round(expressiveness, 2),
            presence=round(presence, 2),
            overall_vision=round(overall, 2),
        )
