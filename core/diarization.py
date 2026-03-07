"""Pyannote speaker diarization wrapper — UPDATED VERSION."""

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
    """A single diarization segment indicating who spoke and when."""
    start: float
    end: float
    speaker_id: str

class SpeakerDiarizer:
    """Wraps ``pyannote.audio`` for speaker diarization."""

    _pipeline: ClassVar[Any | None] = None
    _pipeline_device: ClassVar[str | None] = None

    def __init__(self, settings: Settings) -> None:
        self._hf_token: str = settings.HF_TOKEN
        self._batch_seconds: int = settings.DIARIZATION_BATCH_SECONDS

    def load_model(self) -> None:
        """Load the pyannote speaker-diarization pipeline (singleton)."""
        import inspect
        logger.info("CORE_DIARIZATION_LOAD_MODEL_V4 (File: %s)", inspect.getfile(self.__class__))
        
        if SpeakerDiarizer._pipeline is not None:
            logger.info("Diarization pipeline already loaded — skipping")
            return

        import torch
        from pyannote.audio import Pipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            logger.warning("CUDA unavailable — diarization will run on CPU (significantly slower)")

        logger.info("Loading pyannote/speaker-diarization-3.1 on %s …", device)
        
        # Using 'token' argument for pyannote.audio 3.1+
        # We also try a fallback in case of version mismatch
        try:
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=self._hf_token,
            )
        except TypeError as e:
            if "unexpected keyword argument 'token'" in str(e):
                logger.info("Falling back to legacy 'use_auth_token' argument")
                pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=self._hf_token,
                )
            else:
                raise

        pipeline.to(torch.device(device))

        SpeakerDiarizer._pipeline = pipeline
        SpeakerDiarizer._pipeline_device = device
        logger.info("Diarization pipeline ready on %s", device)

    def diarize(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
    ) -> list[DiarizationSegment]:
        """Run speaker diarization on an audio array."""
        if SpeakerDiarizer._pipeline is None:
            raise RuntimeError("Diarization pipeline not loaded — call load_model() first")

        import torch

        waveform = torch.from_numpy(audio).unsqueeze(0).float()
        input_data = {"waveform": waveform, "sample_rate": sample_rate}

        diarization = SpeakerDiarizer._pipeline(input_data)
        
        # Handle different return types (Annotation vs DiarizeOutput vs legacy)
        if not hasattr(diarization, "itertracks"):
            # V4 discovery confirmed it has 'speaker_diarization'
            for attr in ["speaker_diarization", "annotation", "results"]:
                if hasattr(diarization, attr):
                    diarization = getattr(diarization, attr)
                    break
        
        # FINAL GUARD: If we STILL don't have itertracks
        if not hasattr(diarization, "itertracks"):
            raise AttributeError(
                f"Diarization output ({type(diarization).__name__}) has no 'itertracks'. "
            )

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
        return segments
