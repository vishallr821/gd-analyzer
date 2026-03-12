"""Response parser — parses LLM JSON output into validated ScorecardBatch models."""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from models.schemas import ScorecardBatch, SpeakerEvaluation, SpeakerScores
from utils.logger import get_logger

logger = get_logger(__name__)

# Regex to strip markdown code fences that LLMs sometimes add despite instructions.
_FENCE_PATTERN = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?\s*```",
    re.DOTALL,
)


class ResponseParser:
    """Parses raw LLM JSON responses into validated :class:`ScorecardBatch` objects.

    Handles common LLM quirks such as wrapping output in markdown code fences.
    On parse failure returns ``None`` and logs the raw response for debugging
    — never crashes.
    """

    def parse(self, raw_response: str) -> ScorecardBatch | None:
        """Parse an LLM response string into a ``ScorecardBatch``.

        Args:
            raw_response: Raw string from the LLM (expected to be JSON).

        Returns:
            A validated ``ScorecardBatch`` or ``None`` if parsing/validation fails.
        """
        cleaned = self._strip_fences(raw_response.strip())

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.error(
                "JSON decode error: %s\nRaw response:\n%s", exc, raw_response
            )
            return None

        try:
            return ScorecardBatch.model_validate(data)
        except ValidationError as exc:
            logger.error(
                "Pydantic validation error: %s\nParsed JSON:\n%s", exc, cleaned
            )
            return None

    def merge_with_previous(
        self,
        current: ScorecardBatch,
        previous: ScorecardBatch | None,
    ) -> ScorecardBatch:
        """Merge current batch scores with previous cumulative scores.

        Uses a word-count-weighted average so that batches with more spoken
        content have proportionally more influence on the final scores.

        Weight formula per score dimension::

            merged = (prev_score * prev_words + curr_score * curr_words)
                     / (prev_words + curr_words)

        Args:
            current: The newly parsed evaluation batch.
            previous: Cumulative evaluation from prior batches, or ``None``
                if this is the first batch.

        Returns:
            A merged ``ScorecardBatch`` with updated scores and counts.
        """
        if previous is None:
            return current

        prev_map: dict[str, SpeakerEvaluation] = {
            s.speaker_id: s for s in previous.speakers
        }

        merged_speakers: list[SpeakerEvaluation] = []

        for curr_spk in current.speakers:
            prev_spk = prev_map.pop(curr_spk.speaker_id, None)

            if prev_spk is None:
                # New speaker not seen in previous batches
                merged_speakers.append(curr_spk)
                continue

            merged_speakers.append(
                self._merge_speaker(curr_spk, prev_spk)
            )

        # Speakers in previous but not in current batch — carry forward as-is
        for leftover_spk in prev_map.values():
            merged_speakers.append(leftover_spk)

        return ScorecardBatch(
            speakers=merged_speakers,
            session_summary=current.session_summary,
            dominant_speaker_id=current.dominant_speaker_id,
            topic_coherence_score=self._weighted_avg(
                current.topic_coherence_score,
                sum(s.word_count for s in current.speakers),
                previous.topic_coherence_score,
                sum(s.word_count for s in previous.speakers),
            ),
        )

    # ── Internal ─────────────────────────────────────────────────────────

    @staticmethod
    def _strip_fences(text: str) -> str:
        """Remove markdown code fences from a string.

        Args:
            text: Raw text potentially wrapped in triple-backtick fences.

        Returns:
            The inner content without fences, or the original text if
            no fences were found.
        """
        match = _FENCE_PATTERN.search(text)
        if match:
            return match.group(1).strip()
        return text

    @staticmethod
    def _weighted_avg(
        curr_value: float,
        curr_weight: int,
        prev_value: float,
        prev_weight: int,
    ) -> float:
        """Compute a weight-based average of two values.

        Args:
            curr_value: Current batch value.
            curr_weight: Current batch weight (word count).
            prev_value: Previous cumulative value.
            prev_weight: Previous cumulative weight (word count).

        Returns:
            Weighted average, or ``curr_value`` if total weight is zero.
        """
        total = curr_weight + prev_weight
        if total == 0:
            return curr_value
        return (prev_value * prev_weight + curr_value * curr_weight) / total

    def _merge_speaker(
        self,
        curr: SpeakerEvaluation,
        prev: SpeakerEvaluation,
    ) -> SpeakerEvaluation:
        """Merge a single speaker's evaluations across batches.

        Args:
            curr: Current batch evaluation.
            prev: Previous cumulative evaluation.

        Returns:
            A merged ``SpeakerEvaluation`` with weighted-average scores
            and accumulated counts.
        """
        cw = curr.word_count
        pw = prev.word_count

        merged_scores = SpeakerScores(
            communication_clarity=self._weighted_avg(
                curr.scores.communication_clarity, cw,
                prev.scores.communication_clarity, pw,
            ),
            logical_reasoning=self._weighted_avg(
                curr.scores.logical_reasoning, cw,
                prev.scores.logical_reasoning, pw,
            ),
            leadership_collaboration=self._weighted_avg(
                curr.scores.leadership_collaboration, cw,
                prev.scores.leadership_collaboration, pw,
            ),
            overall=self._weighted_avg(
                curr.scores.overall, cw,
                prev.scores.overall, pw,
            ),
        )

        # Merge behavioral tags — union of both sets
        all_tags = list(set(prev.behavioral_tags) | set(curr.behavioral_tags))

        return SpeakerEvaluation(
            speaker_id=curr.speaker_id,
            display_name=curr.display_name,
            behavioral_tags=all_tags,
            scores=merged_scores,
            feedback=curr.feedback,  # Latest feedback replaces previous
            interruption_count=prev.interruption_count + curr.interruption_count,
            word_count=pw + cw,
        )


def merge_vision_scores(
    scorecard: ScorecardBatch,
    vision_metrics: dict,
) -> ScorecardBatch:
    """Merge vision-derived scores into an existing scorecard.

    For each speaker that has sufficient vision data (≥ 30 frames ≈ 2 s),
    computes a :class:`VisionScores` via :class:`VisionScorer`, stores the
    result on ``speaker.vision_scores``, and sets ``speaker.combined_overall``
    to ``0.7 * audio_overall + 0.3 * vision_overall``.

    This function is safe to call even if vision is disabled or if
    ``vision_metrics`` is empty — it simply returns the scorecard unchanged.

    Args:
        scorecard: The LLM-produced scorecard batch.
        vision_metrics: Mapping of speaker IDs to VisionMetrics objects.

    Returns:
        The mutated scorecard with vision scores merged in.
    """
    if not vision_metrics:
        return scorecard

    try:
        from vision.vision_scorer import VisionScorer

        scorer = VisionScorer()

        for speaker in scorecard.speakers:
            vm = vision_metrics.get(speaker.speaker_id)
            if vm is None:
                continue
            if not hasattr(vm, "frames_analyzed") or vm.frames_analyzed < 30:
                continue

            vs = scorer.compute_scores(vm)
            speaker.vision_scores = {
                "eye_contact": vs.eye_contact,
                "head_stability": vs.head_stability,
                "active_listening": vs.active_listening,
                "expressiveness": vs.expressiveness,
                "presence": vs.presence,
                "overall_vision": vs.overall_vision,
            }
            speaker.combined_overall = round(
                speaker.scores.overall * 0.7 + vs.overall_vision * 0.3, 2,
            )
            logger.info(
                "Vision merged for %s: audio=%.2f, vision=%.2f, combined=%.2f",
                speaker.speaker_id,
                speaker.scores.overall,
                vs.overall_vision,
                speaker.combined_overall,
            )

    except ImportError:
        logger.debug("Vision scorer not available — skipping vision merge")
    except Exception as exc:
        logger.warning("Vision merge failed (non-fatal): %s", exc)

    return scorecard
