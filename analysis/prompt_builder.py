"""Prompt builder — loads templates and formats structured prompts for LLM evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from models.schemas import Utterance
from utils.logger import get_logger

logger = get_logger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "config" / "prompts"


class PromptBuilder:
    """Constructs system and user prompts from template files and transcript data.

    Loads prompt templates from disk on first use and caches them for subsequent
    calls.

    Args:
        prompts_dir: Directory containing prompt template files.
                     Defaults to ``config/prompts/``.
    """

    def __init__(self, prompts_dir: Path = _PROMPTS_DIR) -> None:
        self._prompts_dir = prompts_dir
        self._system_prompt_cache: str | None = None
        self._batch_template_cache: str | None = None

    # ── Public API ───────────────────────────────────────────────────────

    def build_batch_prompt(
        self,
        utterances: list[Utterance],
        topic: str,
        batch_number: int,
        elapsed_seconds: float,
        previous_scores: dict | None = None,
        vision_metrics: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Build the system and user prompts for a single analysis batch.

        Args:
            utterances: Transcript utterances for this batch.
            topic: The group discussion topic.
            batch_number: Sequential batch number (1-based).
            elapsed_seconds: Total elapsed time in the session so far.
            previous_scores: Cumulative scores from prior batches, or
                ``None`` for the first batch.
            vision_metrics: Per-speaker VisionMetrics objects from Thread 4,
                or ``None`` if vision is disabled.

        Returns:
            A ``(system_prompt, user_prompt)`` tuple ready to send to the LLM.
        """
        system_prompt = self._load_system_prompt()
        batch_template = self._load_batch_template()

        transcript_block = self._format_transcript(utterances)
        previous_scores_json = json.dumps(
            previous_scores if previous_scores is not None else {},
            indent=2,
        )

        # ── Compute quantitative data for LLM calibration ────────────────
        speaker_word_counts: dict[str, int] = {}
        speaker_talk_time: dict[str, float] = {}
        interruption_events: list[dict[str, str | float]] = []

        for utt in utterances:
            wc = len(utt.text.split())
            speaker_word_counts[utt.speaker_id] = (
                speaker_word_counts.get(utt.speaker_id, 0) + wc
            )
            duration = utt.end_time - utt.start_time
            speaker_talk_time[utt.speaker_id] = (
                speaker_talk_time.get(utt.speaker_id, 0.0) + duration
            )
            if utt.is_interruption:
                interruption_events.append({
                    "interrupter": utt.speaker_id,
                    "at_seconds": round(utt.start_time, 1),
                })

        total_session_words = sum(speaker_word_counts.values())
        dominant_speaker_by_time = (
            max(speaker_talk_time, key=speaker_talk_time.get)  # type: ignore[arg-type]
            if speaker_talk_time
            else "UNKNOWN"
        )

        user_prompt = batch_template.format(
            topic=topic,
            transcript_block=transcript_block,
            elapsed_seconds=f"{elapsed_seconds:.1f}",
            batch_number=batch_number,
            previous_scores_json=previous_scores_json,
            speaker_word_counts_json=json.dumps(speaker_word_counts),
            total_session_words=total_session_words,
            dominant_speaker_by_time=dominant_speaker_by_time,
            interruption_events_json=json.dumps(interruption_events, indent=2),
        )

        # ── Append vision metrics block (supplementary) ──────────────────
        vision_block = self._format_vision_metrics(vision_metrics)
        if vision_block:
            user_prompt += "\n\n" + vision_block

        logger.info(
            "Built batch prompt #%d — %d utterances, %.1fs elapsed, %d total words",
            batch_number,
            len(utterances),
            elapsed_seconds,
            total_session_words,
        )
        return system_prompt, user_prompt

    # ── Template loading (cached) ────────────────────────────────────────

    def _load_system_prompt(self) -> str:
        """Load and cache the HR evaluator system prompt from ``system_hr.txt``.

        Returns:
            System prompt string.

        Raises:
            FileNotFoundError: If the template file does not exist.
        """
        if self._system_prompt_cache is None:
            path = self._prompts_dir / "system_hr.txt"
            self._system_prompt_cache = path.read_text(encoding="utf-8")
            logger.info("Loaded system prompt from %s", path)
        return self._system_prompt_cache

    @staticmethod
    def _format_vision_metrics(
        vision_metrics: dict[str, Any] | None,
    ) -> str:
        """Format VisionMetrics objects into a prompt-ready text block.

        Args:
            vision_metrics: Mapping of speaker IDs to VisionMetrics objects,
                or ``None`` if vision is disabled.

        Returns:
            Formatted text block, or empty string if no data available.
        """
        if not vision_metrics:
            return ""

        vision_block: dict[str, dict[str, float | int]] = {}
        for speaker_id, vm in vision_metrics.items():
            # vm may be a VisionMetrics object (with properties) or a dict
            if hasattr(vm, "eye_contact_pct"):
                vision_block[speaker_id] = {
                    "eye_contact_pct": round(vm.eye_contact_pct, 1),
                    "head_stability_score": round(vm.head_stability_score, 1),
                    "smile_pct": round(vm.smile_pct, 1),
                    "nod_count": vm.nod_count,
                    "attention_pct": round(vm.attention_pct, 1),
                    "presence_pct": round(vm.presence_pct, 1),
                }
            elif isinstance(vm, dict):
                vision_block[speaker_id] = vm

        if not vision_block:
            return ""

        return (
            "--- VISION METRICS (supplementary non-verbal analysis) ---\n"
            + json.dumps(vision_block, indent=2)
            + "\n--- END VISION METRICS ---"
        )

    # ── Template loading (cached) ────────────────────────────────────────

    def _load_batch_template(self) -> str:
        """Load and cache the batch analysis template from ``analysis_batch.txt``.

        Returns:
            Batch template string with placeholders.

        Raises:
            FileNotFoundError: If the template file does not exist.
        """
        if self._batch_template_cache is None:
            path = self._prompts_dir / "analysis_batch.txt"
            self._batch_template_cache = path.read_text(encoding="utf-8")
            logger.info("Loaded batch template from %s", path)
        return self._batch_template_cache

    # ── Transcript formatting ────────────────────────────────────────────

    @staticmethod
    def _format_transcript(utterances: list[Utterance]) -> str:
        """Format utterances as a timestamped transcript block.

        Each line is formatted as::

            [HH:MM:SS] SPEAKER_ID: text

        Args:
            utterances: Ordered list of utterances.

        Returns:
            Multi-line transcript string.
        """
        lines: list[str] = []
        for utt in utterances:
            timestamp = _seconds_to_hms(utt.start_time)
            lines.append(f"[{timestamp}] {utt.speaker_id}: {utt.text}")
        return "\n".join(lines)


def _seconds_to_hms(seconds: float) -> str:
    """Convert a float timestamp to ``HH:MM:SS`` format.

    Args:
        seconds: Time in seconds.

    Returns:
        Formatted string like ``"00:05:23"``.
    """
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"
