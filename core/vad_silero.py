"""Silero VAD wrapper for precise speech segmentation."""

from __future__ import annotations

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from utils.logger import get_logger

logger = get_logger(__name__)


class SileroVAD:
    """Wraps Silero VAD for accurate speech segment detection."""

    def __init__(self) -> None:
        self.model = None

    def load_model(self) -> None:
        """Load Silero VAD model on GPU if available."""
        if self.model is not None:
            return

        logger.info("Loading Silero VAD model...")
        self.model = load_silero_vad()
        logger.info("Silero VAD model loaded successfully.")

    def get_speech_segments(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        threshold: float = 0.3,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 300,
        speech_pad_ms: int = 400,
    ) -> list[dict[str, float]]:
        """Return list of {"start": float, "end": float} in seconds."""
        if self.model is None:
            self.load_model()

        # Convert float32 numpy to tensor
        tensor = torch.from_numpy(audio.astype(np.float32))

        try:
            segments = get_speech_timestamps(
                tensor,
                self.model,
                threshold=threshold,
                sampling_rate=sample_rate,
                min_speech_duration_ms=min_speech_duration_ms,
                min_silence_duration_ms=min_silence_duration_ms,
                speech_pad_ms=speech_pad_ms,
                return_seconds=True,
            )
            return segments
        except Exception as e:
            logger.error(f"Silero VAD error: {e}")
            return []

    def get_clean_audio(
        self,
        audio: np.ndarray,
        segments: list[dict[str, float]],
        sample_rate: int = 16000,
    ) -> tuple[np.ndarray, list[dict[str, float]]]:
        """Return concatenated clean audio and a map of clean to original timestamps."""
        if not segments:
            return np.array([], dtype=np.float32), []

        clean_chunks = []
        timestamp_map = []
        current_clean_time = 0.0

        for seg in segments:
            start_sample = int(seg["start"] * sample_rate)
            end_sample = int(seg["end"] * sample_rate)
            chunk = audio[start_sample:end_sample]
            clean_chunks.append(chunk)

            duration = len(chunk) / sample_rate
            timestamp_map.append({
                "clean_start": current_clean_time,
                "clean_end": current_clean_time + duration,
                "orig_start": seg["start"],
                "orig_end": seg["start"] + duration,
            })
            current_clean_time += duration

        clean_audio = np.concatenate(clean_chunks) if clean_chunks else np.array([], dtype=np.float32)
        
        orig_duration = len(audio) / sample_rate
        clean_duration = len(clean_audio) / sample_rate
        logger.debug(f"Silero clean audio: {clean_duration:.2f}s speech / {orig_duration:.2f}s total ({clean_duration/orig_duration*100:.1f}%)")
        
        return clean_audio, timestamp_map

    def is_speech(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        threshold: float = 0.3,
    ) -> bool:
        """Quick check - returns True if audio contains any speech."""
        segments = self.get_speech_segments(
            audio, 
            sample_rate=sample_rate, 
            threshold=threshold,
            min_speech_duration_ms=100,
            min_silence_duration_ms=100,
            speech_pad_ms=0,
        )
        return len(segments) > 0
