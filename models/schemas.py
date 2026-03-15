"""Pydantic v2 data models and application settings for GD Analyzer."""

from __future__ import annotations

import enum
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ── Enums ────────────────────────────────────────────────────────────────────


class LLMProvider(str, enum.Enum):
    """Supported LLM provider backends."""

    OPENAI = "openai"
    GROK = "grok"
    LOCAL = "local"


# ── Core Domain Models ───────────────────────────────────────────────────────


class Speaker(BaseModel):
    """Represents a detected speaker in the group discussion."""

    id: str = Field(..., description="Unique speaker identifier (e.g. SPEAKER_00)")
    label: str | None = Field(default=None, description="Optional human-readable name")
    total_talk_time_seconds: float = Field(default=0.0, ge=0.0)


class Utterance(BaseModel):
    """A single spoken segment attributed to a speaker."""

    speaker_id: str = Field(..., description="Reference to Speaker.id")
    text: str = Field(..., description="Transcribed text content")
    start_time: float = Field(..., ge=0.0, description="Start timestamp in seconds")
    end_time: float = Field(..., ge=0.0, description="End timestamp in seconds")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    is_interruption: bool = Field(
        default=False,
        description="True if this utterance overlaps with another speaker within 500ms",
    )

    @field_validator("end_time")
    @classmethod
    def end_after_start(cls, v: float, info: Any) -> float:
        """Ensure end_time is not before start_time."""
        start = info.data.get("start_time")
        if start is not None and v < start:
            msg = f"end_time ({v}) must be >= start_time ({start})"
            raise ValueError(msg)
        return v


class Scorecard(BaseModel):
    """LLM-generated evaluation scorecard for a single speaker."""

    speaker_id: str = Field(..., description="Reference to Speaker.id")
    communication_score: float = Field(..., ge=0.0, le=10.0)
    leadership_score: float = Field(..., ge=0.0, le=10.0)
    reasoning_score: float = Field(..., ge=0.0, le=10.0)
    teamwork_score: float = Field(..., ge=0.0, le=10.0)
    overall_score: float = Field(..., ge=0.0, le=10.0)
    strengths: list[str] = Field(default_factory=list)
    areas_for_improvement: list[str] = Field(default_factory=list)
    summary: str = Field(default="", description="Brief narrative assessment")


# ── LLM Output Models (JSON schema for deterministic parsing) ────────────


class BehavioralTag(str, enum.Enum):
    """Behavioral tags assignable to speakers by the LLM evaluator."""

    INITIATOR = "INITIATOR"
    FACILITATOR = "FACILITATOR"
    CONCLUDER = "CONCLUDER"
    DEVIL_ADVOCATE = "DEVIL_ADVOCATE"
    PASSIVE = "PASSIVE"


class SpeakerScores(BaseModel):
    """Numeric evaluation scores for a single speaker."""

    communication_clarity: float = Field(..., ge=1.0, le=10.0)
    logical_reasoning: float = Field(..., ge=1.0, le=10.0)
    leadership_collaboration: float = Field(..., ge=1.0, le=10.0)
    overall: float = Field(..., ge=1.0, le=10.0)


class SpeakerEvaluation(BaseModel):
    """Complete evaluation of a single speaker from the LLM response."""

    speaker_id: str = Field(..., description="Speaker identifier from the transcript")
    display_name: str = Field(..., description="Human-readable name (Speaker_A style if unknown)")
    behavioral_tags: list[BehavioralTag] = Field(default_factory=list)
    scores: SpeakerScores
    feedback: str = Field(..., description="1-2 sentences, actionable, professional tone")
    interruption_count: int = Field(default=0, ge=0)
    word_count: int = Field(default=0, ge=0)

    # ── Vision (supplementary, filled post-LLM by merge_vision_scores) ──
    vision_scores: dict | None = Field(
        default=None,
        description="VisionScores dict from the vision scorer, if available",
    )
    combined_overall: float | None = Field(
        default=None,
        description="0.7 * audio overall + 0.3 * vision overall, if vision available",
    )


class ScorecardBatch(BaseModel):
    """Top-level LLM evaluation response for a batch of transcript data.

    Matches the exact JSON schema defined in the system prompt.
    """

    speakers: list[SpeakerEvaluation] = Field(default_factory=list)
    session_summary: str = Field(
        default="", description="2-3 sentences summarizing discussion quality"
    )
    dominant_speaker_id: str = Field(default="", description="Speaker who talked the most")
    topic_coherence_score: float = Field(default=5.0, ge=1.0, le=10.0)


class Session(BaseModel):
    """Represents a complete group discussion analysis session."""

    session_id: str = Field(..., description="Unique session identifier")
    created_at: datetime = Field(default_factory=datetime.now)
    speakers: list[Speaker] = Field(default_factory=list)
    utterances: list[Utterance] = Field(default_factory=list)
    scorecards: list[Scorecard] = Field(default_factory=list)
    duration_seconds: float = Field(default=0.0, ge=0.0)


# ── Live Session State (used by SessionOrchestrator) ─────────────────────


class SpeakerStats(BaseModel):
    """Running statistics for a single speaker during a live session."""

    speaker_id: str = Field(..., description="Speaker identifier")
    total_words: int = Field(default=0, ge=0)
    total_duration_seconds: float = Field(default=0.0, ge=0.0)
    interruption_count: int = Field(default=0, ge=0)
    turn_count: int = Field(default=0, ge=0)
    latest_scorecard: SpeakerEvaluation | None = Field(
        default=None,
        description="Most recent LLM evaluation for this speaker",
    )


class SessionState(BaseModel):
    """Full state of a live recording/analysis session.

    Thread-safe reads are achieved by deep-copying this model via
    ``model_copy(deep=True)``.
    """

    session_id: str = Field(..., description="UUID4 session identifier")
    topic: str = Field(default="", description="Group discussion topic")
    status: Literal["idle", "recording", "processing", "stopped", "error"] = Field(
        default="idle",
    )
    error_message: str = Field(default="", description="Error details if status is 'error'")
    started_at: datetime | None = Field(default=None)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    utterances: list[Utterance] = Field(default_factory=list)
    speaker_stats: dict[str, SpeakerStats] = Field(default_factory=dict)
    scorecard: ScorecardBatch | None = Field(default=None)
    batch_count: int = Field(default=0, ge=0)
    word_buffer: list[Utterance] = Field(
        default_factory=list,
        description="Utterances not yet sent to the LLM for analysis",
    )

    # ── Vision (Thread 4) ─────────────────────────────────────────────
    vision_metrics: dict[str, Any] = Field(
        default_factory=dict,
        description="Per-speaker VisionMetrics objects (stored as Any to avoid circular import)",
    )
    face_speaker_map: dict[int, str] = Field(
        default_factory=dict,
        description="face_id → speaker_id mapping",
    )
    latest_annotated_frame: bytes | None = Field(
        default=None,
        description="JPEG-encoded annotated camera frame for Streamlit display",
    )
    camera_available: bool = Field(
        default=False,
        description="Whether the camera was successfully opened",
    )


# ── Application Settings ────────────────────────────────────────────────────

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
_SETTINGS_YAML = _CONFIG_DIR / "settings.yaml"


def _load_yaml_defaults(yaml_path: Path) -> dict[str, Any]:
    """Load default values from settings.yaml if the file exists.

    Args:
        yaml_path: Path to the YAML configuration file.

    Returns:
        Dictionary of configuration values, or empty dict if file missing.
    """
    if yaml_path.is_file():
        with yaml_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
            return data if isinstance(data, dict) else {}
    return {}


class Settings(BaseSettings):
    """Application settings loaded from .env and config/settings.yaml.

    Priority (highest → lowest):
        1. Environment variables / .env file
        2. config/settings.yaml defaults
        3. Field defaults defined here
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Secrets (from .env only) ──
    HF_TOKEN: str = Field(..., description="HuggingFace API token for pyannote models")
    LLM_API_KEY: str = Field(..., description="API key for the configured LLM provider")
    GEMINI_API_KEY: str = Field(
        default="",
        description="Deprecated (was used for Gemini). See GOOGLE_APPLICATION_CREDENTIALS.",
    )
    GOOGLE_APPLICATION_CREDENTIALS: str = Field(
        default="",
        description="Path to Google Cloud Service Account JSON key for Speech-to-Text",
    )

    # ── Provider selection ──
    LLM_PROVIDER: LLMProvider = Field(
        default=LLMProvider.OPENAI,
        description="LLM backend: openai | grok | local",
    )

    WHISPER_MODEL_SIZE: str = Field(default="base")
    TRANSCRIPTION_LANGUAGE: str = Field(
        default="en",
        description="Two-letter language code for Whisper transcription",
    )
    SAMPLE_RATE: int = Field(default=16000, gt=0)
    CHUNK_DURATION_MS: int = Field(default=30, gt=0)
    DIARIZATION_BATCH_SECONDS: int = Field(default=25, gt=0)
    BUFFER_OVERLAP_SECONDS: int = Field(default=3, ge=0)
    MIN_SPEAKERS: int = Field(default=2, ge=1)
    MAX_SPEAKERS: int = Field(default=8, ge=1)
    SPEAKER_REGISTRY_SIMILARITY_THRESHOLD: float = Field(default=0.60, ge=0.0, le=1.0)
    LLM_BATCH_WORD_COUNT: int = Field(default=300, gt=0)
    
    # ── Silero VAD ──
    SILERO_VAD_THRESHOLD: float = Field(default=0.3)
    SILERO_MIN_SPEECH_MS: int = Field(default=250)
    SILERO_MIN_SILENCE_MS: int = Field(default=300)
    SILERO_SPEECH_PAD_MS: int = Field(default=400)

    # ── Vision (Thread 4) ──
    VISION_ENABLED: bool = Field(default=True)
    VISION_CAMERA_DEVICE_INDEX: int = Field(default=0, ge=0)
    VISION_FPS: int = Field(default=15, gt=0)
    VISION_MAX_FACES: int = Field(default=8, ge=1)
    VISION_EYE_CONTACT_YAW_THRESHOLD: float = Field(default=20.0, gt=0.0)
    VISION_EYE_CONTACT_PITCH_THRESHOLD: float = Field(default=15.0, gt=0.0)
    VISION_MIN_FACE_DURATION_SECONDS: float = Field(default=1.0, ge=0.0)
    VISION_ANNOTATE_FRAME: bool = Field(default=True)

    # ── Vision scoring ──
    VISION_SMILE_MOUTH_THRESHOLD: float = Field(default=0.12, ge=0.0, le=1.0)
    VISION_SMILE_EYE_THRESHOLD: float = Field(default=0.30, ge=0.0, le=1.0)
    VISION_ATTENTION_YAW_LIMIT: float = Field(default=35.0, gt=0.0)
    VISION_NOD_MIN_PITCH: float = Field(default=8.0, gt=0.0)
    VISION_NOD_MIN_DISTANCE: int = Field(default=8, gt=0)
    VISION_NOD_MIN_PROMINENCE: float = Field(default=5.0, gt=0.0)
    VISION_SCORE_WEIGHT_EYE_CONTACT: float = Field(default=0.30, ge=0.0, le=1.0)
    VISION_SCORE_WEIGHT_STABILITY: float = Field(default=0.20, ge=0.0, le=1.0)
    VISION_SCORE_WEIGHT_LISTENING: float = Field(default=0.25, ge=0.0, le=1.0)
    VISION_SCORE_WEIGHT_EXPRESSION: float = Field(default=0.15, ge=0.0, le=1.0)
    VISION_SCORE_WEIGHT_PRESENCE: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _inject_yaml_defaults(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Merge YAML defaults beneath env / .env values."""
        yaml_defaults = _load_yaml_defaults(_SETTINGS_YAML)
        env_keys = {k.upper() for k in os.environ}
        for key, val in yaml_defaults.items():
            upper_key = key.upper()
            # Only skip if explicitly set via environment variable or .env
            if upper_key not in env_keys:
                values[upper_key] = val
        return values
