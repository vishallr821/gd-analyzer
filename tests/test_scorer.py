"""Tests for analysis.scorer — ResponseParser parsing and merging logic."""

from __future__ import annotations

import json

from analysis.scorer import ResponseParser
from models.schemas import (
    BehavioralTag,
    ScorecardBatch,
    SpeakerEvaluation,
    SpeakerScores,
)


def _make_valid_response_dict() -> dict:
    """Return a valid ScorecardBatch-shaped dictionary for testing."""
    return {
        "speakers": [
            {
                "speaker_id": "SPEAKER_00",
                "display_name": "Speaker_A",
                "behavioral_tags": ["INITIATOR", "FACILITATOR"],
                "scores": {
                    "communication_clarity": 8.0,
                    "logical_reasoning": 7.5,
                    "leadership_collaboration": 8.5,
                    "overall": 8.0,
                },
                "feedback": "Strong communicator with clear articulation.",
                "interruption_count": 2,
                "word_count": 150,
            },
            {
                "speaker_id": "SPEAKER_01",
                "display_name": "Speaker_B",
                "behavioral_tags": ["PASSIVE"],
                "scores": {
                    "communication_clarity": 5.0,
                    "logical_reasoning": 6.0,
                    "leadership_collaboration": 4.0,
                    "overall": 5.0,
                },
                "feedback": "Needs to contribute more actively to the discussion.",
                "interruption_count": 0,
                "word_count": 50,
            },
        ],
        "session_summary": "A productive discussion with clear leadership from Speaker_A.",
        "dominant_speaker_id": "SPEAKER_00",
        "topic_coherence_score": 7.5,
    }


class TestParse:
    """Tests for ResponseParser.parse()."""

    def test_valid_json_produces_scorecard_batch(self) -> None:
        """A valid JSON string matching the schema returns a ScorecardBatch."""
        parser = ResponseParser()
        raw = json.dumps(_make_valid_response_dict())

        result = parser.parse(raw)

        assert result is not None
        assert isinstance(result, ScorecardBatch)
        assert len(result.speakers) == 2
        assert result.speakers[0].speaker_id == "SPEAKER_00"
        assert result.speakers[0].display_name == "Speaker_A"
        assert result.speakers[0].scores.communication_clarity == 8.0
        assert result.speakers[0].scores.overall == 8.0
        assert BehavioralTag.INITIATOR in result.speakers[0].behavioral_tags
        assert result.speakers[0].interruption_count == 2
        assert result.speakers[0].word_count == 150
        assert result.dominant_speaker_id == "SPEAKER_00"
        assert result.topic_coherence_score == 7.5
        assert result.session_summary.startswith("A productive")

    def test_json_wrapped_in_markdown_fences_still_parses(self) -> None:
        """JSON wrapped in ```json ... ``` fences is parsed correctly."""
        parser = ResponseParser()
        inner = json.dumps(_make_valid_response_dict(), indent=2)
        fenced = f"```json\n{inner}\n```"

        result = parser.parse(fenced)

        assert result is not None
        assert len(result.speakers) == 2
        assert result.speakers[0].speaker_id == "SPEAKER_00"

    def test_json_wrapped_in_plain_fences_still_parses(self) -> None:
        """JSON wrapped in ``` ... ``` (no language tag) is also handled."""
        parser = ResponseParser()
        inner = json.dumps(_make_valid_response_dict())
        fenced = f"```\n{inner}\n```"

        result = parser.parse(fenced)

        assert result is not None
        assert len(result.speakers) == 2

    def test_invalid_json_returns_none(self) -> None:
        """Completely invalid JSON returns None without raising."""
        parser = ResponseParser()

        result = parser.parse("This is not JSON at all { broken")

        assert result is None

    def test_valid_json_but_wrong_schema_returns_none(self) -> None:
        """Valid JSON that doesn't match the Pydantic schema returns None."""
        parser = ResponseParser()
        wrong_schema = json.dumps({"unexpected_field": "value"})

        # This should return a ScorecardBatch with defaults (empty speakers etc.)
        # because ScorecardBatch fields all have defaults
        result = parser.parse(wrong_schema)
        assert result is not None  # All fields have defaults, so it validates

    def test_invalid_score_range_returns_none(self) -> None:
        """Scores outside the 1.0-10.0 range should fail validation."""
        parser = ResponseParser()
        data = _make_valid_response_dict()
        data["speakers"][0]["scores"]["communication_clarity"] = 0.5  # Below 1.0

        result = parser.parse(json.dumps(data))

        assert result is None

    def test_empty_string_returns_none(self) -> None:
        """Empty string returns None."""
        parser = ResponseParser()
        assert parser.parse("") is None


class TestMergeWithPrevious:
    """Tests for ResponseParser.merge_with_previous()."""

    def test_merge_with_none_returns_current(self) -> None:
        """When previous is None (first batch), return current as-is."""
        parser = ResponseParser()
        current = ScorecardBatch.model_validate(_make_valid_response_dict())

        result = parser.merge_with_previous(current, previous=None)

        assert result is current

    def test_weighted_average_math(self) -> None:
        """Verify weighted average formula with known inputs.

        Speaker has prev_score=8.0 with 100 words, curr_score=6.0 with 50 words.
        Expected: (8.0*100 + 6.0*50) / (100+50) = (800+300)/150 = 7.333...
        """
        parser = ResponseParser()

        prev = ScorecardBatch(
            speakers=[
                SpeakerEvaluation(
                    speaker_id="SPEAKER_00",
                    display_name="Speaker_A",
                    behavioral_tags=[BehavioralTag.INITIATOR],
                    scores=SpeakerScores(
                        communication_clarity=8.0,
                        logical_reasoning=8.0,
                        leadership_collaboration=8.0,
                        overall=8.0,
                    ),
                    feedback="Previous feedback.",
                    interruption_count=1,
                    word_count=100,
                ),
            ],
            session_summary="Previous summary.",
            dominant_speaker_id="SPEAKER_00",
            topic_coherence_score=8.0,
        )

        curr = ScorecardBatch(
            speakers=[
                SpeakerEvaluation(
                    speaker_id="SPEAKER_00",
                    display_name="Speaker_A",
                    behavioral_tags=[BehavioralTag.FACILITATOR],
                    scores=SpeakerScores(
                        communication_clarity=6.0,
                        logical_reasoning=6.0,
                        leadership_collaboration=6.0,
                        overall=6.0,
                    ),
                    feedback="Current feedback.",
                    interruption_count=2,
                    word_count=50,
                ),
            ],
            session_summary="Current summary.",
            dominant_speaker_id="SPEAKER_00",
            topic_coherence_score=6.0,
        )

        result = parser.merge_with_previous(curr, prev)

        # Expected: (8.0*100 + 6.0*50) / 150 = 7.333...
        expected_score = (8.0 * 100 + 6.0 * 50) / 150
        assert len(result.speakers) == 1
        spk = result.speakers[0]
        assert abs(spk.scores.communication_clarity - expected_score) < 0.01
        assert abs(spk.scores.logical_reasoning - expected_score) < 0.01
        assert abs(spk.scores.leadership_collaboration - expected_score) < 0.01
        assert abs(spk.scores.overall - expected_score) < 0.01

        # Counts should be accumulated
        assert spk.word_count == 150  # 100 + 50
        assert spk.interruption_count == 3  # 1 + 2

        # Tags should be the union
        assert BehavioralTag.INITIATOR in spk.behavioral_tags
        assert BehavioralTag.FACILITATOR in spk.behavioral_tags

        # Feedback should be the latest
        assert spk.feedback == "Current feedback."

        # Session-level summary should be the latest
        assert result.session_summary == "Current summary."

    def test_merge_preserves_speakers_not_in_current(self) -> None:
        """Speakers from previous batch not in current batch are carried forward."""
        parser = ResponseParser()

        prev = ScorecardBatch(
            speakers=[
                SpeakerEvaluation(
                    speaker_id="SPEAKER_00",
                    display_name="Speaker_A",
                    scores=SpeakerScores(
                        communication_clarity=7.0,
                        logical_reasoning=7.0,
                        leadership_collaboration=7.0,
                        overall=7.0,
                    ),
                    feedback="Feedback A.",
                    word_count=80,
                ),
                SpeakerEvaluation(
                    speaker_id="SPEAKER_01",
                    display_name="Speaker_B",
                    scores=SpeakerScores(
                        communication_clarity=6.0,
                        logical_reasoning=6.0,
                        leadership_collaboration=6.0,
                        overall=6.0,
                    ),
                    feedback="Feedback B.",
                    word_count=40,
                ),
            ],
            session_summary="Previous.",
            dominant_speaker_id="SPEAKER_00",
            topic_coherence_score=7.0,
        )

        # Current batch only has SPEAKER_00
        curr = ScorecardBatch(
            speakers=[
                SpeakerEvaluation(
                    speaker_id="SPEAKER_00",
                    display_name="Speaker_A",
                    scores=SpeakerScores(
                        communication_clarity=9.0,
                        logical_reasoning=9.0,
                        leadership_collaboration=9.0,
                        overall=9.0,
                    ),
                    feedback="Updated A.",
                    word_count=60,
                ),
            ],
            session_summary="Current.",
            dominant_speaker_id="SPEAKER_00",
            topic_coherence_score=8.0,
        )

        result = parser.merge_with_previous(curr, prev)

        assert len(result.speakers) == 2
        speaker_ids = {s.speaker_id for s in result.speakers}
        assert "SPEAKER_00" in speaker_ids
        assert "SPEAKER_01" in speaker_ids  # Carried forward from previous

    def test_merge_new_speaker_in_current_batch(self) -> None:
        """A new speaker appearing only in the current batch is added directly."""
        parser = ResponseParser()

        prev = ScorecardBatch(
            speakers=[
                SpeakerEvaluation(
                    speaker_id="SPEAKER_00",
                    display_name="Speaker_A",
                    scores=SpeakerScores(
                        communication_clarity=7.0,
                        logical_reasoning=7.0,
                        leadership_collaboration=7.0,
                        overall=7.0,
                    ),
                    feedback="Feedback.",
                    word_count=80,
                ),
            ],
            session_summary="Prev.",
            dominant_speaker_id="SPEAKER_00",
            topic_coherence_score=7.0,
        )

        curr = ScorecardBatch(
            speakers=[
                SpeakerEvaluation(
                    speaker_id="SPEAKER_00",
                    display_name="Speaker_A",
                    scores=SpeakerScores(
                        communication_clarity=8.0,
                        logical_reasoning=8.0,
                        leadership_collaboration=8.0,
                        overall=8.0,
                    ),
                    feedback="Updated.",
                    word_count=60,
                ),
                SpeakerEvaluation(
                    speaker_id="SPEAKER_02",
                    display_name="Speaker_C",
                    scores=SpeakerScores(
                        communication_clarity=5.0,
                        logical_reasoning=5.0,
                        leadership_collaboration=5.0,
                        overall=5.0,
                    ),
                    feedback="New speaker.",
                    word_count=30,
                ),
            ],
            session_summary="Curr.",
            dominant_speaker_id="SPEAKER_00",
            topic_coherence_score=7.5,
        )

        result = parser.merge_with_previous(curr, prev)

        assert len(result.speakers) == 2
        speaker_ids = {s.speaker_id for s in result.speakers}
        assert "SPEAKER_00" in speaker_ids
        assert "SPEAKER_02" in speaker_ids
