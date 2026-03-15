"""Faster-Whisper speech-to-text wrapper with word-level timestamps."""

from __future__ import annotations

import dataclasses
from dataclasses import field

import numpy as np
import numpy.typing as npt

from models.schemas import Settings
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class WordTiming:
    """A single word with timing and probability metadata."""

    word: str
    start: float
    end: float
    probability: float


@dataclasses.dataclass(slots=True)
class TranscriptSegment:
    """A single transcription segment with timing, confidence, and word-level detail.

    Attributes:
        start: Segment start time in seconds (globally offset).
        end: Segment end time in seconds (globally offset).
        text: Transcribed text content.
        confidence: Model confidence / average log-probability mapped to 0–1.
        words: Word-level timestamps (populated when ``word_timestamps=True``).
    """

    start: float
    end: float
    text: str
    confidence: float
    words: list[WordTiming] = field(default_factory=list)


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

    def _has_sufficient_audio_energy(
        self, audio_array: np.ndarray, min_rms: float = 0.001
    ) -> bool:
        """Return False if the audio is essentially silence.
        
        Whisper hallucinates when fed near-silent audio.
        """
        rms = np.sqrt(np.mean(audio_array.astype(np.float32) ** 2))
        return rms > min_rms

    def _is_hallucination(self, text: str, threshold: int = 4) -> bool:
        """Detect if a transcribed segment is a Whisper hallucination loop.
        
        Returns True if the same phrase repeats more than `threshold` times.
        """
        if not text or len(text) < 10:
            return False
        
        words = text.lower().split()
        if len(words) < 6:
            return False
        
        # Check for phrase-level repetition (2-5 word phrases)
        for phrase_len in range(2, 6):
            for start in range(len(words) - phrase_len):
                phrase = tuple(words[start:start + phrase_len])
                # Count how many times this phrase appears in the full word list
                count = sum(
                    1 for i in range(len(words) - phrase_len + 1)
                    if tuple(words[i:i + phrase_len]) == phrase
                )
                if count >= threshold:
                    return True
        
        return False

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str = "en",
        offset_seconds: float = 0.0,
        timestamp_map: list[dict[str, float]] | None = None,
    ) -> list[TranscriptSegment]:
        """Transcribe an audio array to text segments with word-level timestamps.

        Args:
            audio: 1-D mono audio samples (float32), at *sample_rate*.
            sample_rate: Sample rate in Hz (typically 16000).
            language: BCP-47 language code (default ``"en"``).
            offset_seconds: Global time offset to add to all timestamps.
                Used when the audio buffer includes overlap from a previous
                buffer — the offset ensures timestamps are globally accurate.

        Returns:
            List of :class:`TranscriptSegment` instances sorted by start time.

        Raises:
            RuntimeError: If :meth:`load_model` has not been called.
        """
        if self._model is None:
            raise RuntimeError(
                "Whisper model not loaded — call load_model() first"
            )

        # FIX 1D: Guard against silent audio buffers
        if not self._has_sufficient_audio_energy(audio):
            logger.debug("Audio buffer too quiet — skipping Whisper inference.")
            return []

        logger.info(
            "Transcribing %.1f s of audio (lang=%s, offset=%.2fs)",
            len(audio) / sample_rate,
            language,
            offset_seconds,
        )

        segments_iter, _info = self._model.transcribe(  # type: ignore[union-attr]
            audio,
            language=language,
            beam_size=5,
            condition_on_previous_text=False,
            no_speech_threshold=0.3,
            word_timestamps=True,
        )

        def remap(t: float) -> float:
            if not timestamp_map:
                return t
            for m in timestamp_map:
                if m["clean_start"] <= t <= m["clean_end"]:
                    return m["orig_start"] + (t - m["clean_start"])
            if t < timestamp_map[0]["clean_start"]:
                return timestamp_map[0]["orig_start"]
            return timestamp_map[-1]["orig_end"]

        results: list[TranscriptSegment] = []
        for seg in segments_iter:
            text = seg.text.strip()
            
            # FIX 1B: Filter out hallucination loops
            if self._is_hallucination(text):
                logger.warning("Hallucination detected and dropped: '%s...'", text[:80])
                continue

            # avg_logprob is negative; map to a rough 0–1 confidence
            confidence = _logprob_to_confidence(seg.avg_logprob)

            # Extract word-level timestamps if available
            word_timings: list[WordTiming] = []
            if seg.words:
                for w in seg.words:
                    word_timings.append(
                        WordTiming(
                            word=w.word.strip(),
                            start=remap(w.start) + offset_seconds,
                            end=remap(w.end) + offset_seconds,
                            probability=w.probability,
                        )
                    )

            results.append(
                TranscriptSegment(
                    start=remap(seg.start) + offset_seconds,
                    end=remap(seg.end) + offset_seconds,
                    text=text,
                    confidence=confidence,
                    words=word_timings,
                )
            )

        logger.info(
            "Transcription produced %d segments (%d total words)",
            len(results),
            sum(len(s.words) for s in results),
        )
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
