"""Faster-Whisper speech-to-text wrapper."""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt

from models.schemas import Settings
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class TranscriptSegment:
    """A single transcription segment with timing and confidence metadata.

    Attributes:
        start: Segment start time in seconds.
        end: Segment end time in seconds.
        text: Transcribed text content.
        confidence: Model confidence / average log-probability mapped to 0–1.
    """

    start: float
    end: float
    text: str
    confidence: float


class WhisperTranscriber:
    """Wraps ``faster-whisper`` for speech-to-text transcription.

    The model is lazily loaded on the first call to :meth:`load_model`.
    CUDA is used when available (``float16``); otherwise falls back to
    CPU (``int8``).

    Args:
        settings: Application settings providing ``WHISPER_MODEL_SIZE``.
    """

    def __init__(self, settings: Settings) -> None:
        self._model_size: str = settings.WHISPER_MODEL_SIZE
        self._model: object | None = None  # faster_whisper.WhisperModel
        self._device: str = ""
        self._compute_type: str = ""

    # ── Public API ───────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Load the Faster-Whisper model.

        Selects ``cuda`` / ``float16`` when a GPU is available, otherwise
        ``cpu`` / ``int8``.  Subsequent calls are no-ops.
        """
        if self._model is not None:
            logger.info("Whisper model already loaded — skipping")
            return

        import torch
        from faster_whisper import WhisperModel  # Lazy import — heavy dependency

        if torch.cuda.is_available():
            self._device = "cuda"
            self._compute_type = "float16"
        else:
            self._device = "cpu"
            self._compute_type = "int8"
            logger.warning(
                "CUDA unavailable — Whisper will run on CPU with int8 "
                "(slower, slightly lower accuracy)"
            )

        logger.info(
            "Loading Whisper model '%s' on %s (%s) …",
            self._model_size,
            self._device,
            self._compute_type,
        )
        self._model = WhisperModel(
            self._model_size,
            device=self._device,
            compute_type=self._compute_type,
        )
        logger.info("Whisper model ready")

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str = "en",
    ) -> list[TranscriptSegment]:
        """Transcribe an audio array to text segments.

        Args:
            audio: 1-D mono audio samples (float32), at *sample_rate*.
            sample_rate: Sample rate in Hz (typically 16000).
            language: BCP-47 language code (default ``"en"``).

        Returns:
            List of :class:`TranscriptSegment` instances sorted by start time.

        Raises:
            RuntimeError: If :meth:`load_model` has not been called.
        """
        if self._model is None:
            raise RuntimeError(
                "Whisper model not loaded — call load_model() first"
            )

        logger.info(
            "Transcribing %.1f s of audio (lang=%s)",
            len(audio) / sample_rate,
            language,
        )

        segments_iter, _info = self._model.transcribe(  # type: ignore[union-attr]
            audio,
            language=language,
            beam_size=5,
            vad_filter=True,
        )

        results: list[TranscriptSegment] = []
        for seg in segments_iter:
            # avg_logprob is negative; map to a rough 0–1 confidence
            confidence = _logprob_to_confidence(seg.avg_logprob)
            results.append(
                TranscriptSegment(
                    start=seg.start,
                    end=seg.end,
                    text=seg.text.strip(),
                    confidence=confidence,
                )
            )

        logger.info("Transcription produced %d segments", len(results))
        return results


# ── Helpers ──────────────────────────────────────────────────────────────────


def _logprob_to_confidence(avg_logprob: float) -> float:
    """Map Whisper's average log-probability to a 0–1 confidence score.

    Uses a simple exponential mapping: ``exp(avg_logprob)``, clamped to [0, 1].

    Args:
        avg_logprob: Average log-probability from Whisper (negative float).

    Returns:
        Confidence score in ``[0.0, 1.0]``.
    """
    import math

    return max(0.0, min(1.0, math.exp(avg_logprob)))
