"""Tests for core.aligner — merging diarization and transcription segments."""

from __future__ import annotations

from core.aligner import TranscriptAligner
from core.diarization import DiarizationSegment
from core.transcription import TranscriptSegment


class TestCleanAlignment:
    """Tests for straightforward, non-overlapping alignments."""

    def test_single_speaker_perfect_overlap(self) -> None:
        """One speaker, one transcript segment that falls entirely within it."""
        aligner = TranscriptAligner()
        diarization = [
            DiarizationSegment(start=0.0, end=5.0, speaker_id="SPEAKER_00"),
        ]
        transcription = [
            TranscriptSegment(start=0.5, end=4.5, text="Hello world", confidence=0.9),
        ]

        result = aligner.align(diarization, transcription)

        assert len(result) == 1
        assert result[0].speaker_id == "SPEAKER_00"
        assert result[0].text == "Hello world"
        assert result[0].confidence == 0.9
        assert result[0].is_interruption is False

    def test_multi_speaker_correct_attribution(self) -> None:
        """Two speakers, two transcript segments — each attributed to the right speaker."""
        aligner = TranscriptAligner()
        diarization = [
            DiarizationSegment(start=0.0, end=5.0, speaker_id="SPEAKER_00"),
            DiarizationSegment(start=5.0, end=10.0, speaker_id="SPEAKER_01"),
        ]
        transcription = [
            TranscriptSegment(start=1.0, end=4.0, text="First speaker talks", confidence=0.85),
            TranscriptSegment(start=6.0, end=9.0, text="Second speaker talks", confidence=0.90),
        ]

        result = aligner.align(diarization, transcription)

        assert len(result) == 2
        assert result[0].speaker_id == "SPEAKER_00"
        assert result[0].text == "First speaker talks"
        assert result[1].speaker_id == "SPEAKER_01"
        assert result[1].text == "Second speaker talks"

    def test_partial_overlap_selects_best_match(self) -> None:
        """Transcript segment partially overlaps two diarization segments.

        Should be attributed to the one with greater overlap.
        """
        aligner = TranscriptAligner()
        diarization = [
            DiarizationSegment(start=0.0, end=3.0, speaker_id="SPEAKER_00"),
            DiarizationSegment(start=3.0, end=8.0, speaker_id="SPEAKER_01"),
        ]
        # Transcript from 2.0–6.0: overlaps SPEAKER_00 by 1s, SPEAKER_01 by 3s
        transcription = [
            TranscriptSegment(start=2.0, end=6.0, text="Crossing boundary", confidence=0.80),
        ]

        result = aligner.align(diarization, transcription)

        assert len(result) == 1
        assert result[0].speaker_id == "SPEAKER_01"  # Greater overlap


class TestInterruptionDetection:
    """Tests for the 500ms-window interruption flag."""

    def test_overlapping_speakers_flagged(self) -> None:
        """Two speakers whose utterances overlap should both be flagged."""
        aligner = TranscriptAligner()
        diarization = [
            DiarizationSegment(start=0.0, end=5.0, speaker_id="SPEAKER_00"),
            DiarizationSegment(start=4.0, end=8.0, speaker_id="SPEAKER_01"),
        ]
        transcription = [
            TranscriptSegment(start=1.0, end=4.8, text="Speaker A talking", confidence=0.9),
            TranscriptSegment(start=4.2, end=7.0, text="Speaker B interrupts", confidence=0.85),
        ]

        result = aligner.align(diarization, transcription)

        assert len(result) == 2
        # Both should be flagged — they overlap temporally with different speakers
        assert result[0].is_interruption is True
        assert result[1].is_interruption is True

    def test_close_but_within_window_flagged(self) -> None:
        """Two different speakers within 500ms gap should be flagged as interruptions."""
        aligner = TranscriptAligner()
        diarization = [
            DiarizationSegment(start=0.0, end=3.0, speaker_id="SPEAKER_00"),
            DiarizationSegment(start=3.3, end=6.0, speaker_id="SPEAKER_01"),
        ]
        transcription = [
            TranscriptSegment(start=0.5, end=2.9, text="Almost done", confidence=0.9),
            TranscriptSegment(start=3.3, end=5.5, text="Quick follow up", confidence=0.88),
        ]

        result = aligner.align(diarization, transcription)

        # Gap is 0.4s (< 0.5s window), so both should be interruptions
        assert result[0].is_interruption is True
        assert result[1].is_interruption is True

    def test_far_apart_speakers_not_flagged(self) -> None:
        """Speakers separated by > 500ms should NOT be flagged."""
        aligner = TranscriptAligner()
        diarization = [
            DiarizationSegment(start=0.0, end=3.0, speaker_id="SPEAKER_00"),
            DiarizationSegment(start=5.0, end=8.0, speaker_id="SPEAKER_01"),
        ]
        transcription = [
            TranscriptSegment(start=0.5, end=2.5, text="First part", confidence=0.9),
            TranscriptSegment(start=5.5, end=7.5, text="Later part", confidence=0.88),
        ]

        result = aligner.align(diarization, transcription)

        assert result[0].is_interruption is False
        assert result[1].is_interruption is False

    def test_same_speaker_consecutive_not_flagged(self) -> None:
        """Same speaker in consecutive segments should NOT be flagged."""
        aligner = TranscriptAligner()
        diarization = [
            DiarizationSegment(start=0.0, end=5.0, speaker_id="SPEAKER_00"),
        ]
        transcription = [
            TranscriptSegment(start=0.0, end=2.0, text="Part one", confidence=0.9),
            TranscriptSegment(start=2.1, end=4.0, text="Part two", confidence=0.9),
        ]

        result = aligner.align(diarization, transcription)

        assert result[0].is_interruption is False
        assert result[1].is_interruption is False


class TestUnmatchedSegments:
    """Tests for transcript segments with no matching diarization."""

    def test_no_diarization_assigns_unknown(self) -> None:
        """Transcript segments with no diarization data → UNKNOWN speaker."""
        aligner = TranscriptAligner()
        transcription = [
            TranscriptSegment(start=0.0, end=3.0, text="Nobody claimed this", confidence=0.7),
        ]

        result = aligner.align(diarization=[], transcription=transcription)

        assert len(result) == 1
        assert result[0].speaker_id == "UNKNOWN"
        assert result[0].text == "Nobody claimed this"

    def test_no_overlap_assigns_unknown(self) -> None:
        """Diarization exists but does not overlap the transcript → UNKNOWN."""
        aligner = TranscriptAligner()
        diarization = [
            DiarizationSegment(start=10.0, end=15.0, speaker_id="SPEAKER_00"),
        ]
        transcription = [
            TranscriptSegment(start=0.0, end=3.0, text="No overlap here", confidence=0.75),
        ]

        result = aligner.align(diarization, transcription)

        assert result[0].speaker_id == "UNKNOWN"

    def test_empty_inputs(self) -> None:
        """Both empty inputs should return an empty list."""
        aligner = TranscriptAligner()
        result = aligner.align(diarization=[], transcription=[])
        assert result == []
