"""Pyannote speaker diarization wrapper."""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from models.schemas import Settings
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class DiarizationSegment:
    """A single diarization segment indicating who spoke and when.

    Attributes:
        start: Segment start time in seconds.
        end: Segment end time in seconds.
        speaker_id: Identified speaker label (e.g. ``SPEAKER_00``).
    """

    start: float
    end: float
    speaker_id: str


class SpeakerDiarizer:
    """Wraps ``pyannote.audio`` for speaker diarization.

    The heavy ``Pipeline`` object is cached as a **class-level singleton** so
    multiple ``SpeakerDiarizer`` instances (or successive calls to
    :meth:`load_model`) do not trigger redundant downloads / GPU transfers.

    Args:
        settings: Application settings providing ``HF_TOKEN`` and
            ``DIARIZATION_BATCH_SECONDS``.
    """

    _pipeline: ClassVar[Any | None] = None
    _pipeline_device: ClassVar[str | None] = None

    def __init__(self, settings: Settings) -> None:
        self._hf_token: str = settings.HF_TOKEN
        self._batch_seconds: int = settings.DIARIZATION_BATCH_SECONDS

    # ── Public API ───────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Load the pyannote speaker-diarization pipeline (singleton).

        Uses CUDA when available; falls back to CPU with a warning.
        Subsequent calls are no-ops if the pipeline is already loaded.
        """
        if SpeakerDiarizer._pipeline is not None:
            logger.info("Diarization pipeline already loaded — skipping")
            return

        import torch
        from pyannote.audio import Pipeline  # Lazy import — heavy dependency

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            logger.warning(
                "CUDA unavailable — diarization will run on CPU (significantly slower)"
            )

        logger.info("Loading pyannote/speaker-diarization-3.1 on %s …", device)
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=self._hf_token,
        )
        pipeline.to(torch.device(device))

        SpeakerDiarizer._pipeline = pipeline
        SpeakerDiarizer._pipeline_device = device
        logger.info("Diarization pipeline ready on %s", device)

    def diarize(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
    ) -> list[DiarizationSegment]:
        """Run speaker diarization on an audio array.

        Args:
            audio: 1-D mono audio samples (float32).
            sample_rate: Sample rate in Hz (typically 16000).

        Returns:
            List of :class:`DiarizationSegment` instances sorted by start time.

        Raises:
            RuntimeError: If :meth:`load_model` has not been called.
        """
        if SpeakerDiarizer._pipeline is None:
            raise RuntimeError(
                "Diarization pipeline not loaded — call load_model() first"
            )

        import torch

        # pyannote expects a dict with "waveform" (1, T) tensor and "sample_rate"
        waveform = torch.from_numpy(audio).unsqueeze(0).float()
        input_data = {"waveform": waveform, "sample_rate": sample_rate}

        logger.info(
            "Running diarization on %.1f s of audio",
            len(audio) / sample_rate,
        )
        diarization = SpeakerDiarizer._pipeline(input_data)

        segments: list[DiarizationSegment] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append(
                DiarizationSegment(
                    start=turn.start,
                    end=turn.end,
                    speaker_id=speaker,
                )
            )

        segments.sort(key=lambda s: s.start)
        logger.info("Diarization produced %d segments", len(segments))
        return segments
