"""Pyannote speaker diarization wrapper with cross-buffer speaker tracking.

Implements:
    - SpeakerRegistry: Maintains stable speaker IDs across buffer boundaries
      using cosine similarity of speaker embedding vectors.
    - Segment merging: Consecutive segments from the same speaker with gap < 0.5s
      are merged, and segments shorter than 0.8s are discarded.
    - min_speakers / max_speakers: Passed to the pyannote pipeline.
"""

from __future__ import annotations

import dataclasses
import threading
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from models.schemas import Settings
from utils.logger import get_logger

logger = get_logger(__name__)

# Minimum segment duration in seconds — shorter segments are discarded.
_MIN_SEGMENT_DURATION_S = 0.8

# Maximum gap (seconds) between consecutive same-speaker segments for merging.
_MERGE_GAP_THRESHOLD_S = 0.5


@dataclasses.dataclass(frozen=True, slots=True)
class DiarizationSegment:
    """A single diarization segment indicating who spoke and when."""
    start: float
    end: float
    speaker_id: str


# ── SpeakerRegistry ──────────────────────────────────────────────────────────


class SpeakerRegistry:
    """Maintains a stable mapping from pyannote's per-buffer speaker labels
    (SPEAKER_00, SPEAKER_01…) to session-level speaker IDs (Speaker_A, Speaker_B…).

    Uses cosine similarity of speaker embedding vectors to re-identify speakers
    across buffer boundaries.
    """

    def __init__(self, similarity_threshold: float = 0.75) -> None:
        self.similarity_threshold = similarity_threshold
        # Maps session_speaker_id -> list of embedding vectors seen for that speaker
        self._embeddings: dict[str, list[np.ndarray]] = {}
        # Maps buffer-local ID -> session_speaker_id for zero-vector fallbacks
        self._temp_mappings: dict[str, str] = {}
        self._lock = threading.Lock()
        self._id_counter = 0

    def _next_id(self) -> str:
        label = f"Speaker_{chr(65 + self._id_counter)}"  # Speaker_A, Speaker_B…
        self._id_counter += 1
        return label

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def resolve(self, buffer_speaker_id: str, embedding: np.ndarray) -> str:
        """Given a pyannote buffer-local speaker ID and its embedding,
        return the stable session-level speaker ID.

        If the embedding matches a known speaker: return their ID.
        If not: register as a new speaker, return new ID.
        """
        # FIX 2C: If embedding is zeros or near-zero, don't try to match — assign new speaker
        if np.linalg.norm(embedding) < 0.01:
            with self._lock:
                # Check if we've seen this buffer_speaker_id before in this buffer
                # If so, assign a consistent but temporary ID
                temp_key = f"_temp_{buffer_speaker_id}"
                if temp_key not in self._temp_mappings:
                    new_id = self._next_id()
                    self._temp_mappings[temp_key] = new_id
                    self._embeddings[new_id] = []
                # Don't use UNKNOWN for short valid speech segments
                return self._temp_mappings.get(temp_key, "UNKNOWN")

        # Normal cosine matching
        with self._lock:
            best_match_id: str | None = None
            best_similarity = 0.0

            for session_id, stored_embeddings in self._embeddings.items():
                if not stored_embeddings:
                    continue
                
                # Compare against the mean embedding for this speaker
                mean_emb = np.mean(stored_embeddings, axis=0)
                if np.linalg.norm(mean_emb) < 0.01:
                    continue
                    
                sim = self._cosine_similarity(embedding, mean_emb)
                if sim > best_similarity:
                    best_similarity = sim
                    best_match_id = session_id

            if best_match_id and best_similarity >= self.similarity_threshold:
                # Known speaker — update their embedding history (keep last 10)
                self._embeddings[best_match_id].append(embedding)
                if len(self._embeddings[best_match_id]) > 10:
                    self._embeddings[best_match_id].pop(0)
                logger.debug(
                    "Speaker %s re-identified as %s (sim=%.3f)",
                    buffer_speaker_id, best_match_id, best_similarity,
                )
                return best_match_id
            else:
                # New speaker
                new_id = self._next_id()
                self._embeddings[new_id] = [embedding]
                logger.info(
                    "New speaker registered: %s (from buffer label %s)",
                    new_id, buffer_speaker_id,
                )
                return new_id


# ── Segment helpers ──────────────────────────────────────────────────────────


def _filter_short_segments(
    segments: list[DiarizationSegment],
) -> list[DiarizationSegment]:
    """Remove segments shorter than _MIN_SEGMENT_DURATION_S."""
    return [s for s in segments if (s.end - s.start) >= _MIN_SEGMENT_DURATION_S]


def _merge_consecutive(
    segments: list[DiarizationSegment],
) -> list[DiarizationSegment]:
    """Merge consecutive segments from the same speaker if gap < _MERGE_GAP_THRESHOLD_S."""
    if not segments:
        return []
    merged = [segments[0]]
    for seg in segments[1:]:
        last = merged[-1]
        if (
            seg.speaker_id == last.speaker_id
            and (seg.start - last.end) < _MERGE_GAP_THRESHOLD_S
        ):
            merged[-1] = DiarizationSegment(
                start=last.start, end=seg.end, speaker_id=last.speaker_id,
            )
        else:
            merged.append(seg)
    return merged


# ── Main Diarizer ────────────────────────────────────────────────────────────


class SpeakerDiarizer:
    """Wraps ``pyannote.audio`` for speaker diarization with cross-buffer
    speaker identity tracking via embedding-based SpeakerRegistry."""

    _pipeline: ClassVar[Any | None] = None
    _pipeline_device: ClassVar[str | None] = None

    def __init__(self, settings: Settings) -> None:
        self._hf_token: str = settings.HF_TOKEN
        self._batch_seconds: int = settings.DIARIZATION_BATCH_SECONDS
        self._min_speakers: int = settings.MIN_SPEAKERS
        self._max_speakers: int = settings.MAX_SPEAKERS
        
        # Load custom threshold from settings
        threshold = settings.SPEAKER_REGISTRY_SIMILARITY_THRESHOLD
        self._registry = SpeakerRegistry(similarity_threshold=threshold)

    def load_model(self) -> None:
        """Load the pyannote speaker-diarization pipeline."""
        if SpeakerDiarizer._pipeline is not None:
            logger.info("Diarization pipeline already loaded — skipping")
            return

        import torch
        from pyannote.audio import Pipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            logger.warning("CUDA unavailable — diarization will run on CPU (significantly slower)")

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

        SpeakerDiarizer._pipeline = pipeline
        SpeakerDiarizer._pipeline_device = device
        logger.info("Diarization pipeline ready on %s", device)

    def diarize(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        offset_seconds: float = 0.0,
        original_segments: list[dict[str, float]] | None = None,
    ) -> list[DiarizationSegment]:
        """Run speaker diarization on an audio array.

        Args:
            audio: 1-D mono float32 audio at *sample_rate*.
            sample_rate: Sample rate in Hz.
            offset_seconds: Global time offset to add to all segment timestamps.
        """
        if SpeakerDiarizer._pipeline is None:
            raise RuntimeError("Diarization pipeline not loaded — call load_model() first")

        import torch

        # Ensure audio is 1-D before unsqueezing
        if audio.ndim > 1:
            audio = audio.flatten()

        waveform = torch.from_numpy(audio).unsqueeze(0).float()
        assert waveform.dim() == 2, f"Expected 2D waveform, got {waveform.shape}"
        input_data = {"waveform": waveform, "sample_rate": sample_rate}

        # Run diarization — no return_embeddings (unsupported in this pyannote version)
        diarization = SpeakerDiarizer._pipeline(
            input_data,
            min_speakers=self._min_speakers,
            max_speakers=self._max_speakers,
        )
        logger.debug("Diarization pipeline returned type: %s", type(diarization).__name__)

        # Handle different return types (Annotation vs DiarizeOutput)
        if not hasattr(diarization, "itertracks"):
            for attr in ["speaker_diarization", "annotation", "results"]:
                if hasattr(diarization, attr):
                    diarization = getattr(diarization, attr)
                    break

        if not hasattr(diarization, "itertracks"):
            raise AttributeError(
                f"Diarization output ({type(diarization).__name__}) has no 'itertracks'."
            )

        # Build raw segments (filtering out short bursts early)
        raw_segments: list[DiarizationSegment] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            if (turn.end - turn.start) < _MIN_SEGMENT_DURATION_S:
                continue
                
            raw_segments.append(
                DiarizationSegment(
                    start=turn.start,
                    end=turn.end,
                    speaker_id=speaker,
                )
            )

        raw_segments.sort(key=lambda s: s.start)
        raw_segments = _merge_consecutive(raw_segments)

        # Resolve stable session-level IDs via MFCC embeddings
        resolved_segments: list[DiarizationSegment] = []
        for seg in raw_segments:
            resolved_id = self._resolve_speaker_mfcc(seg, audio, sample_rate)
            resolved_segments.append(
                DiarizationSegment(
                    start=seg.start,
                    end=seg.end,
                    speaker_id=resolved_id,
                )
            )

        # Merge again after ID resolution
        resolved_segments = _merge_consecutive(resolved_segments)

        # Build timestamp map from original segments
        timestamp_map = []
        if original_segments:
            current_clean = 0.0
            for seg in original_segments:
                dur = seg["end"] - seg["start"]
                timestamp_map.append({
                    "clean_start": current_clean,
                    "clean_end": current_clean + dur,
                    "orig_start": seg["start"],
                    "orig_end": seg["end"]
                })
                current_clean += dur

        def remap(t: float) -> float:
            if not timestamp_map:
                return t
            for m in timestamp_map:
                if m["clean_start"] <= t <= m["clean_end"]:
                    return m["orig_start"] + (t - m["clean_start"])
            if t < timestamp_map[0]["clean_start"]:
                return timestamp_map[0]["orig_start"]
            return timestamp_map[-1]["orig_end"]

        remapped_segments: list[DiarizationSegment] = []
        for seg in resolved_segments:
            remapped_segments.append(
                DiarizationSegment(
                    start=remap(seg.start) + offset_seconds,
                    end=remap(seg.end) + offset_seconds,
                    speaker_id=seg.speaker_id,
                )
            )

        remapped_segments = _merge_consecutive(remapped_segments)

        # Rename to match standard variable going downstream
        resolved_segments = remapped_segments

        logger.info(
            "Diarization produced %d segments (%d unique speakers)",
            len(resolved_segments),
            len({s.speaker_id for s in resolved_segments}),
        )
        return resolved_segments

    def _extract_simple_embedding(self, audio_crop: np.ndarray, sample_rate: int) -> np.ndarray:
        """Compute a simple but effective speaker embedding using MFCCs.
        No separate model needed — works on CPU with librosa.
        """
        import librosa
        if len(audio_crop) < sample_rate * 0.5:
            return np.zeros(40)
        
        # Normalize audio
        audio_float = audio_crop.astype(np.float32)
        audio_float = audio_float / (np.max(np.abs(audio_float)) + 1e-8)
        
        # Compute 40 MFCCs and take the mean across time
        mfccs = librosa.feature.mfcc(y=audio_float, sr=sample_rate, n_mfcc=40)
        return np.mean(mfccs, axis=1)  # shape: (40,)

    def _resolve_speaker_mfcc(
        self,
        seg: DiarizationSegment,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
    ) -> str:
        """Resolve a buffer-local speaker label to a stable session-level ID
        using our custom MFCC audio crop fallback."""

        # Crop audio for this segment
        start_sample = max(0, int(seg.start * sample_rate))
        end_sample = min(len(audio), int(seg.end * sample_rate))
        audio_crop = audio[start_sample:end_sample]

        # Use 0 embeddings for too short things (handled gracefully by registry)
        if len(audio_crop) < sample_rate * 0.5:
            return self._registry.resolve(seg.speaker_id, np.zeros(40))

        try:
            embedding = self._extract_simple_embedding(audio_crop, sample_rate)
            return self._registry.resolve(seg.speaker_id, embedding)

        except Exception as exc:
            logger.debug(
                "MFCC Embedding extraction failed for %s (%.1fs–%.1fs): %s — using raw label",
                seg.speaker_id, seg.start, seg.end, exc,
            )
            return seg.speaker_id
