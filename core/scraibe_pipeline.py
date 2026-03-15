"""ScrAIbe-style pipeline: diarize first, then transcribe per speaker segment.

Implements the same architecture as ScrAIbe (https://github.com/JSchmie/ScrAIbe)
using Pyannote for diarization and Google Cloud Speech-to-Text for transcription.

Pipeline flow:
    1. Pyannote diarization → speaker-labelled time segments
    2. For each segment: crop audio → Google Cloud Speech-to-Text transcription
    3. Result: list[Utterance] with accurate speaker attribution

This eliminates the error-prone "transcribe-all + diarize-all + align" approach.
"""

from __future__ import annotations

import io
import struct
import threading
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from models.schemas import Settings, Utterance
from utils.logger import get_logger

logger = get_logger(__name__)

# Minimum segment duration in seconds — shorter segments produce poor transcription.
_MIN_SEGMENT_DURATION_S = 0.8

# Maximum gap (seconds) between same-speaker segments for merging.
_MERGE_GAP_THRESHOLD_S = 0.5


class ScrAIbePipeline:
    """Diarize-first, transcribe-per-segment pipeline inspired by ScrAIbe.

    Uses Pyannote for diarization and Google Cloud Speech-to-Text for transcription.
    Diarizes the full buffer first, then transcribes each speaker's audio
    crop individually via the Speech API.

    Args:
        settings: Application settings providing all tunable parameters.
    """

    _dia_pipeline: ClassVar[Any | None] = None
    _dia_pipeline_device: ClassVar[str | None] = None

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._hf_token: str = settings.HF_TOKEN
        self._speech_client: Any | None = None
        self._load_lock = threading.Lock()

    # ── Model Loading ────────────────────────────────────────────────────

    def load_models(self) -> None:
        """Load Pyannote diarization and initialize Google Speech client."""
        self._load_diarization_model()
        self._init_speech_client()

    def _load_diarization_model(self) -> None:
        """Load the pyannote speaker-diarization pipeline (class-level singleton)."""
        if ScrAIbePipeline._dia_pipeline is not None:
            logger.info("Diarization pipeline already loaded — skipping")
            return

        import torch
        from pyannote.audio import Pipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            logger.warning(
                "CUDA unavailable — diarization will run on CPU (significantly slower)"
            )

        logger.info("Loading pyannote/speaker-diarization-3.1 on %s …", device)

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
        ScrAIbePipeline._dia_pipeline = pipeline
        ScrAIbePipeline._dia_pipeline_device = device
        logger.info("Diarization pipeline ready on %s", device)

    def _init_speech_client(self) -> None:
        """Initialize the Google Cloud Speech-to-Text client."""
        if self._speech_client is not None:
            logger.info("Speech client already initialized — skipping")
            return

        import os
        from pathlib import Path
        from google.cloud import speech
        
        # Google ADC requires this variable explicitly in the OS environment
        if getattr(self._settings, "GOOGLE_APPLICATION_CREDENTIALS", None):
            abs_path = Path(self._settings.GOOGLE_APPLICATION_CREDENTIALS).resolve()
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(abs_path)

        self._speech_client = speech.SpeechClient()
        logger.info("Google Cloud Speech client initialized")

    # ── Main Pipeline ────────────────────────────────────────────────────

    def process_buffer(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        offset_seconds: float = 0.0,
        original_segments: list[dict[str, float]] | None = None,
    ) -> list[Utterance]:
        """Process an audio buffer using the ScrAIbe pattern.

        Steps:
            1. Run Pyannote diarization on the full buffer
            2. Merge consecutive same-speaker segments
            3. For each segment, crop audio and transcribe with Whisper
            4. Return speaker-attributed Utterances with global timestamps

        Args:
            audio: 1-D mono float32 audio at *sample_rate*.
            sample_rate: Sample rate in Hz (typically 16000).
            offset_seconds: Global time offset added to all timestamps.
            original_segments: VAD speech segments for timestamp remapping.

        Returns:
            List of Utterances with speaker attribution, sorted by time.
        """
        if ScrAIbePipeline._dia_pipeline is None:
            raise RuntimeError(
                "Diarization pipeline not loaded — call load_models() first"
            )
        if self._speech_client is None:
            raise RuntimeError(
                "Speech client not initialized — call load_models() first"
            )

        # ── Step 1: Diarize the full buffer ──────────────────────────────
        diar_segments = self._diarize(audio, sample_rate)

        if not diar_segments:
            logger.debug("No diarization segments — skipping transcription")
            return []

        # ── Step 2: Build timestamp remap (VAD clean → original time) ────
        timestamp_map = self._build_timestamp_map(original_segments)

        # ── Step 3: For each segment, crop and transcribe ────────────────
        utterances: list[Utterance] = []
        language = self._settings.TRANSCRIPTION_LANGUAGE or "en"

        for seg in diar_segments:
            # Crop audio for this speaker segment
            start_sample = max(0, int(seg["start"] * sample_rate))
            end_sample = min(len(audio), int(seg["end"] * sample_rate))
            audio_crop = audio[start_sample:end_sample]

            duration = len(audio_crop) / sample_rate
            if duration < 0.3:
                continue  # Too short for reliable transcription

            # Skip near-silent crops
            rms = float(np.sqrt(np.mean(audio_crop.astype(np.float32) ** 2)))
            if rms < 0.001:
                continue

            # Transcribe this speaker's audio crop
            text = self._transcribe_segment(
                audio_crop, language, sample_rate=sample_rate
            )
            if not text or len(text.strip()) < 2:
                continue

            # Check for hallucination (repeated phrases)
            if self._is_hallucination(text):
                logger.warning(
                    "Hallucination detected and dropped: '%s...'", text[:80]
                )
                continue

            # Remap timestamps from clean audio to original timeline
            orig_start = self._remap_time(seg["start"], timestamp_map)
            orig_end = self._remap_time(seg["end"], timestamp_map)

            utterances.append(
                Utterance(
                    speaker_id=seg["speaker"],
                    text=text.strip(),
                    start_time=orig_start + offset_seconds,
                    end_time=orig_end + offset_seconds,
                    confidence=seg.get("confidence", 0.85),
                    is_interruption=False,
                )
            )

        # ── Step 4: Detect interruptions ─────────────────────────────────
        utterances = self._detect_interruptions(utterances)

        logger.info(
            "ScrAIbe pipeline produced %d utterances (%d speakers)",
            len(utterances),
            len({u.speaker_id for u in utterances}),
        )
        return utterances

    # ── Diarization ──────────────────────────────────────────────────────

    def _diarize(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
    ) -> list[dict[str, Any]]:
        """Run Pyannote diarization and return structured segments.

        Returns:
            List of dicts: [{"start": float, "end": float, "speaker": str}, ...]
        """
        import torch

        if audio.ndim > 1:
            audio = audio.flatten()

        waveform = torch.from_numpy(audio).unsqueeze(0).float()
        input_data = {"waveform": waveform, "sample_rate": sample_rate}

        diarization = ScrAIbePipeline._dia_pipeline(
            input_data,
            min_speakers=self._settings.MIN_SPEAKERS,
            max_speakers=self._settings.MAX_SPEAKERS,
        )

        # Extract segments from Pyannote Annotation object
        if not hasattr(diarization, "itertracks"):
            for attr in ["speaker_diarization", "annotation", "results"]:
                if hasattr(diarization, attr):
                    diarization = getattr(diarization, attr)
                    break

        if not hasattr(diarization, "itertracks"):
            raise AttributeError(
                f"Diarization output ({type(diarization).__name__}) has no 'itertracks'."
            )

        # ScrAIbe-style: merge consecutive same-speaker segments
        raw_segments: list[dict[str, Any]] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            duration = turn.end - turn.start
            if duration < _MIN_SEGMENT_DURATION_S:
                continue

            raw_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker,
            })

        raw_segments.sort(key=lambda s: s["start"])

        # Merge consecutive same-speaker segments (ScrAIbe does this too)
        merged = self._merge_consecutive(raw_segments)

        logger.info(
            "Diarization: %d raw → %d merged segments (%d speakers)",
            len(raw_segments),
            len(merged),
            len({s["speaker"] for s in merged}),
        )
        return merged

    @staticmethod
    def _merge_consecutive(
        segments: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Merge consecutive segments from the same speaker if gap < threshold."""
        if not segments:
            return []

        merged = [segments[0].copy()]
        for seg in segments[1:]:
            last = merged[-1]
            if (
                seg["speaker"] == last["speaker"]
                and (seg["start"] - last["end"]) < _MERGE_GAP_THRESHOLD_S
            ):
                merged[-1]["end"] = seg["end"]
            else:
                merged.append(seg.copy())
        return merged

    # ── Transcription ────────────────────────────────────────────────────

    def _transcribe_segment(
        self,
        audio_crop: npt.NDArray[np.float32],
        language: str,
        sample_rate: int = 16000,
    ) -> str:
        """Transcribe a single speaker's audio crop using Google Cloud Speech-to-Text.

        Sends the audio to Google Cloud and returns the transcribed text.
        """
        from google.cloud import speech
        import numpy as np

        # Clip and convert float32 [-1.0, 1.0] → int16
        audio_clipped = np.clip(audio_crop, -1.0, 1.0)
        pcm_int16 = (audio_clipped * 32767).astype(np.int16)
        pcm_bytes = pcm_int16.tobytes()

        # Google Speech requires precise BCP-47 codes.
        if language == "en":
            language = "en-US"

        try:
            logger.debug(
                "Sending %d bytes of LINEAR16 PCM to Google Speech (lang=%s, sr=%d)",
                len(pcm_bytes), language, sample_rate
            )
            audio = speech.RecognitionAudio(content=pcm_bytes)
            # Use explicit LINEAR16 encoding and provide sample rate/language
            config = speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=sample_rate,
                language_code=language,
                enable_automatic_punctuation=True,
            )

            # Detect short audio and use synchronous request
            response = self._speech_client.recognize(config=config, audio=audio)

            text_chunks = []
            for result in response.results:
                text_chunks.append(result.alternatives[0].transcript.strip())

            text = " ".join(text_chunks)
            logger.debug("GCP transcription: '%s'", text[:100])
            return text

        except Exception as exc:
            logger.error("GCP transcription failed: %s", exc)
            return ""



    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _build_timestamp_map(
        original_segments: list[dict[str, float]] | None,
    ) -> list[dict[str, float]]:
        """Build a mapping from clean audio time → original audio time."""
        if not original_segments:
            return []

        timestamp_map = []
        current_clean = 0.0
        for seg in original_segments:
            dur = seg["end"] - seg["start"]
            timestamp_map.append({
                "clean_start": current_clean,
                "clean_end": current_clean + dur,
                "orig_start": seg["start"],
                "orig_end": seg["end"],
            })
            current_clean += dur
        return timestamp_map

    @staticmethod
    def _remap_time(
        t: float,
        timestamp_map: list[dict[str, float]],
    ) -> float:
        """Remap a timestamp from clean audio space to original audio space."""
        if not timestamp_map:
            return t
        for m in timestamp_map:
            if m["clean_start"] <= t <= m["clean_end"]:
                return m["orig_start"] + (t - m["clean_start"])
        if t < timestamp_map[0]["clean_start"]:
            return timestamp_map[0]["orig_start"]
        return timestamp_map[-1]["orig_end"]

    @staticmethod
    def _is_hallucination(text: str, threshold: int = 4) -> bool:
        """Detect if transcribed text is a Whisper hallucination loop."""
        if not text or len(text) < 10:
            return False

        words = text.lower().split()
        if len(words) < 6:
            return False

        for phrase_len in range(2, 6):
            for start in range(len(words) - phrase_len):
                phrase = tuple(words[start : start + phrase_len])
                count = sum(
                    1
                    for i in range(len(words) - phrase_len + 1)
                    if tuple(words[i : i + phrase_len]) == phrase
                )
                if count >= threshold:
                    return True

        return False

    @staticmethod
    def _detect_interruptions(utterances: list[Utterance]) -> list[Utterance]:
        """Flag utterances as interruptions when speakers overlap."""
        for i in range(1, len(utterances)):
            prev, curr = utterances[i - 1], utterances[i]
            if (
                curr.speaker_id != prev.speaker_id
                and curr.start_time < prev.end_time - 0.3
                and prev.end_time - prev.start_time > 0.5
            ):
                utterances[i] = utterances[i].model_copy(
                    update={"is_interruption": True}
                )
        return utterances
