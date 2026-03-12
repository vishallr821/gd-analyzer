"""Shared pytest fixtures for GD Analyzer tests."""

from __future__ import annotations

import pytest

from models.schemas import Scorecard, Speaker, Utterance


@pytest.fixture()
def sample_speakers() -> list[Speaker]:
    """Return a list of sample Speaker objects for testing."""
    return [
        Speaker(id="SPEAKER_00", label="Alice", total_talk_time_seconds=45.0),
        Speaker(id="SPEAKER_01", label="Bob", total_talk_time_seconds=32.5),
    ]


@pytest.fixture()
def sample_utterances() -> list[Utterance]:
    """Return a list of sample Utterance objects for testing."""
    return [
        Utterance(
            speaker_id="SPEAKER_00",
            text="I think we should focus on the key issues first.",
            start_time=0.0,
            end_time=3.5,
            confidence=0.92,
        ),
        Utterance(
            speaker_id="SPEAKER_01",
            text="That's a good point, let me build on that.",
            start_time=3.8,
            end_time=6.2,
            confidence=0.88,
        ),
        Utterance(
            speaker_id="SPEAKER_00",
            text="Exactly, and we also need to consider the budget constraints.",
            start_time=6.5,
            end_time=10.0,
            confidence=0.95,
        ),
    ]


@pytest.fixture()
def sample_scorecard() -> Scorecard:
    """Return a sample Scorecard object for testing."""
    return Scorecard(
        speaker_id="SPEAKER_00",
        communication_score=8.5,
        leadership_score=7.0,
        reasoning_score=8.0,
        teamwork_score=7.5,
        overall_score=7.8,
        strengths=["Clear articulation", "Logical flow"],
        areas_for_improvement=["Could invite others to speak more"],
        summary="Strong communicator with good analytical skills.",
    )
