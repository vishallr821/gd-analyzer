"""Prompt builder — loads templates and formats structured prompts for LLM evaluation."""

from __future__ import annotations

import json
from pathlib import Path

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
    ) -> tuple[str, str]:
        """Build the system and user prompts for a single analysis batch.

        Args:
            utterances: Transcript utterances for this batch.
            topic: The group discussion topic.
            batch_number: Sequential batch number (1-based).
            elapsed_seconds: Total elapsed time in the session so far.
            previous_scores: Cumulative scores from prior batches, or
                ``None`` for the first batch.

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

        user_prompt = batch_template.format(
            topic=topic,
            transcript_block=transcript_block,
            elapsed_seconds=f"{elapsed_seconds:.1f}",
            batch_number=batch_number,
            previous_scores_json=previous_scores_json,
        )

        logger.info(
            "Built batch prompt #%d — %d utterances, %.1fs elapsed",
            batch_number,
            len(utterances),
            elapsed_seconds,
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
