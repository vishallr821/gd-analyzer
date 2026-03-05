"""Aligner — merges diarization segments with transcription segments by timestamp."""

from __future__ import annotations

from core.diarization import DiarizationSegment
from core.transcription import TranscriptSegment
from models.schemas import Utterance
from utils.logger import get_logger

logger = get_logger(__name__)

# Two speakers are considered "interrupting" if their segments are active
# within this time window (in seconds).
_INTERRUPTION_WINDOW_S = 0.5

# Speaker ID assigned when no diarization segment overlaps a transcript.
_UNKNOWN_SPEAKER = "UNKNOWN"


class TranscriptAligner:
    """Aligns diarization and transcription results into speaker-attributed Utterances.

    For each :class:`TranscriptSegment`, the diarization segment with the
    greatest temporal overlap is selected.  Segments with no overlap are
    assigned ``speaker_id="UNKNOWN"``.  Utterances where two different
    speakers are active within a 500 ms window are flagged as interruptions.
    """

    def align(
        self,
        diarization: list[DiarizationSegment],
        transcription: list[TranscriptSegment],
    ) -> list[Utterance]:
        """Align diarization and transcription segments by timestamp overlap.

        Args:
            diarization: Speaker-labelled time segments from the diarizer.
            transcription: Text segments with timestamps from Whisper.

        Returns:
            List of :class:`Utterance` instances with speaker attribution
            and interruption flags, sorted by start time.
        """
        utterances: list[Utterance] = []

        for tseg in transcription:
            speaker_id = self._find_best_speaker(tseg, diarization)
            utterances.append(
                Utterance(
                    speaker_id=speaker_id,
                    text=tseg.text,
                    start_time=tseg.start,
                    end_time=tseg.end,
                    confidence=tseg.confidence,
                    is_interruption=False,  # set in second pass
                )
            )

        # Second pass: mark interruptions
        self._mark_interruptions(utterances)

        logger.info(
            "Aligned %d transcript segments → %d utterances (%d interruptions)",
            len(transcription),
            len(utterances),
            sum(1 for u in utterances if u.is_interruption),
        )
        return utterances

    # ── Internal ─────────────────────────────────────────────────────────

    @staticmethod
    def _compute_overlap(
        seg_start: float,
        seg_end: float,
        ref_start: float,
        ref_end: float,
    ) -> float:
        """Compute the temporal overlap in seconds between two intervals.

        Args:
            seg_start: Start of the first interval.
            seg_end: End of the first interval.
            ref_start: Start of the second interval.
            ref_end: End of the second interval.

        Returns:
            Overlap duration in seconds (``>= 0``).
        """
        overlap_start = max(seg_start, ref_start)
        overlap_end = min(seg_end, ref_end)
        return max(0.0, overlap_end - overlap_start)

    def _find_best_speaker(
        self,
        tseg: TranscriptSegment,
        diarization: list[DiarizationSegment],
    ) -> str:
        """Find the diarization segment with maximum overlap for a transcript segment.

        Args:
            tseg: A single transcript segment.
            diarization: All diarization segments.

        Returns:
            Speaker ID of the best-matching diarization segment, or
            ``"UNKNOWN"`` if no overlap exists.
        """
        best_speaker = _UNKNOWN_SPEAKER
        best_overlap = 0.0

        for dseg in diarization:
            overlap = self._compute_overlap(
                tseg.start, tseg.end,
                dseg.start, dseg.end,
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = dseg.speaker_id

        return best_speaker

    @staticmethod
    def _mark_interruptions(utterances: list[Utterance]) -> None:
        """Flag utterances as interruptions based on speaker overlap.

        An utterance is marked as an interruption if another utterance from a
        *different* speaker is active within a 500 ms window of it.

        Args:
            utterances: Mutable list of utterances (modified in place).
        """
        for i, utt_a in enumerate(utterances):
            for j, utt_b in enumerate(utterances):
                if i == j:
                    continue
                if utt_a.speaker_id == utt_b.speaker_id:
                    continue
                if utt_a.speaker_id == _UNKNOWN_SPEAKER:
                    continue

                # Check if the two utterances are within the interruption window
                gap = max(
                    utt_b.start_time - utt_a.end_time,
                    utt_a.start_time - utt_b.end_time,
                )
                # If gap is negative they overlap; if gap < window they're close enough
                if gap < _INTERRUPTION_WINDOW_S:
                    utt_a.is_interruption = True
                    break  # Only need to find one overlapping neighbour
