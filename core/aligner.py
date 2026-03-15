"""Aligner — merges diarization segments with transcription segments by timestamp.

Supports both word-level and segment-level alignment. When word-level
timestamps are available (from ``word_timestamps=True`` in Whisper), the
aligner uses per-word speaker attribution for more accurate results.
"""

from __future__ import annotations

from core.diarization import DiarizationSegment
from core.transcription import TranscriptSegment, WordTiming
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
    greatest temporal overlap is selected.  When word-level timestamps are
    available, the aligner uses per-word speaker attribution for finer results.
    Utterances where two different speakers are active within a 500 ms window
    are flagged as interruptions.
    """

    def align(
        self,
        diarization: list[DiarizationSegment],
        transcription: list[TranscriptSegment],
        visual_speaking_map: dict[str, bool] | None = None,
    ) -> list[Utterance]:
        """Align diarization and transcription segments by timestamp overlap.

        Uses word-level timestamps for alignment when available; falls back
        to segment-level timestamps if ``words`` is empty. Resolves diarization
        overlaps if ``visual_speaking_map`` identifies an active speaker.

        Args:
            diarization: Speaker-labelled time segments from the diarizer.
            transcription: Text segments with timestamps from Whisper.

        Returns:
            List of :class:`Utterance` instances with speaker attribution
            and interruption flags, sorted by start time.
        """
        utterances: list[Utterance] = []

        for segment in transcription:
            if not segment.words:
                # Fall back to segment-level overlap
                speaker = self._find_speaker_by_overlap(segment, diarization, visual_speaking_map)
                utterances.append(self._make_utterance(segment, speaker))
                continue

            # Assign each word to a speaker based on its midpoint timestamp
            word_speakers: list[str] = []
            for word in segment.words:
                word_mid = (word.start + word.end) / 2.0
                speaker = self._find_speaker_at_time(
                    word_mid, diarization, visual_speaking_map
                )
                word_speakers.append(speaker)

            # Group consecutive words by speaker → split segment if needed
            groups = self._group_consecutive(segment.words, word_speakers)
            for words_group, speaker_id in groups:
                text = " ".join(w.word for w in words_group).strip()
                if len(text) < 3:
                    continue  # skip noise fragments
                
                confidence = sum(w.probability for w in words_group) / len(words_group)
                utterances.append(
                    Utterance(
                        speaker_id=speaker_id,
                        text=text,
                        start_time=words_group[0].start,
                        end_time=words_group[-1].end,
                        confidence=confidence,
                        is_interruption=False,  # Computed separately later
                    )
                )

        # Re-compute interruptions after full alignment
        utterances = self._detect_interruptions(utterances)

        logger.info(
            "Aligned %d transcript segments → %d utterances (%d interruptions)",
            len(transcription),
            len(utterances),
            sum(1 for u in utterances if u.is_interruption),
        )
        return utterances

    def _group_consecutive(
        self, words: list[WordTiming], speakers: list[str]
    ) -> list[tuple[list[WordTiming], str]]:
        """Group words into chunks based on contiguous speaker assignment."""
        if not words:
            return []

        groups: list[tuple[list[WordTiming], str]] = []
        current_group = [words[0]]
        current_speaker = speakers[0]

        for i in range(1, len(words)):
            if speakers[i] == current_speaker:
                current_group.append(words[i])
            else:
                groups.append((current_group, current_speaker))
                current_group = [words[i]]
                current_speaker = speakers[i]

        groups.append((current_group, current_speaker))
        return groups

    def _make_utterance(self, tseg: TranscriptSegment, speaker_id: str) -> Utterance:
        """Create an Utterance for a segment fallback."""
        return Utterance(
            speaker_id=speaker_id,
            text=tseg.text,
            start_time=tseg.start,
            end_time=tseg.end,
            confidence=tseg.confidence,
            is_interruption=False,
        )

    def _find_speaker_by_overlap(
        self, 
        tseg: TranscriptSegment, 
        diarization: list[DiarizationSegment],
        visual_speaking_map: dict[str, bool] | None = None,
    ) -> str:
        """Find the diarization segment with the most overlap with the TranscriptSegment."""
        best_speaker = _UNKNOWN_SPEAKER
        best_overlap = 0.0

        for dseg in diarization:
            overlap_start = max(tseg.start, dseg.start)
            overlap_end = min(tseg.end, dseg.end)
            overlap = max(0.0, overlap_end - overlap_start)

            if overlap > best_overlap:
                # If visual map exists, prioritize visually active speakers in overlaps
                if visual_speaking_map and visual_speaking_map.get(dseg.speaker_id, False):
                    # Give a boost to visually active speakers
                    overlap *= 10.0
                
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = dseg.speaker_id

        return best_speaker

    def _find_speaker_at_time(
        self,
        t: float,
        segments: list[DiarizationSegment],
        visual_speaking_map: dict[str, bool] | None,
    ) -> str:
        """Find the speaker active precisely at timestamp t, or the nearest one.
        Resolves overlaps using `visual_speaking_map` if provided.
        """
        if not segments:
            return _UNKNOWN_SPEAKER

        overlapping = [seg for seg in segments if seg.start <= t <= seg.end]
        
        if len(overlapping) == 1:
            return overlapping[0].speaker_id
        elif len(overlapping) > 1:
            # Tie breaker: Visual VAD via mouth-open ratio
            if visual_speaking_map:
                for seg in overlapping:
                    if visual_speaking_map.get(seg.speaker_id, False):
                        logger.info(f"Visual VAD resolved overlap: {seg.speaker_id} confirmed speaking")
                        return seg.speaker_id

            # Fallback to the speaker with the longest segment
            return max(overlapping, key=lambda s: s.end - s.start).speaker_id

        # t falls in a gap — assign to nearest segment
        nearest = min(segments, key=lambda s: min(abs(s.start - t), abs(s.end - t)))
        return nearest.speaker_id

    def _detect_interruptions(self, utterances: list[Utterance]) -> list[Utterance]:
        """Flag utterances as interruptions.
        
        An interruption occurs if a new speaker starts speaking while the previous
        speaker was still active (or right after), causing an overlap.
        """
        for i in range(1, len(utterances)):
            prev, curr = utterances[i - 1], utterances[i]
            if (
                curr.speaker_id != prev.speaker_id
                and curr.start_time < prev.end_time - 0.3  # overlap > 300ms
                and prev.end_time - prev.start_time > 0.5   # prev turn was substantial
            ):
                utterances[i] = utterances[i].model_copy(update={"is_interruption": True})
        return utterances
