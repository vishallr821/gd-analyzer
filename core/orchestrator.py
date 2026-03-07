"""SessionOrchestrator — threaded pipeline connecting audio capture to LLM analysis.

Threading model:
    Thread 1 (audio)       : AudioCapture → VAD → pushes 12s buffers to audio_queue.
    Thread 2 (diarization) : Consumes audio buffers → diarize + transcribe → utterance_queue.
    Thread 3 (analysis)    : Accumulates utterances → triggers LLM at word threshold.

All shared state access is guarded by a ``threading.Lock``.  Inter-thread
communication uses ``queue.Queue``.
"""

from __future__ import annotations

import json
import queue
import struct
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

from analysis.llm_client import LLMClient
from analysis.prompt_builder import PromptBuilder
from analysis.scorer import ResponseParser
from core.aligner import TranscriptAligner
from core.audio_capture import AudioCapture
from core.diarization import SpeakerDiarizer
from core.transcription import WhisperTranscriber
from core.vad import VoiceActivityDetector
from models.schemas import (
    ScorecardBatch,
    SessionState,
    Settings,
    SpeakerStats,
    Utterance,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Sentinel value pushed to queues to signal shutdown.
_SENTINEL = None

# 10 % overlap between consecutive audio buffers to avoid cutting mid-word.
_BUFFER_OVERLAP_RATIO = 0.10

# Bytes per sample for 16-bit PCM mono audio.
_BYTES_PER_SAMPLE = 2

# Reports directory (auto-created)
_REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


class SessionOrchestrator:
    """Threaded orchestrator that wires audio capture → diarization →
    transcription → LLM analysis into a live session.

    Args:
        settings: Application settings providing all tunable parameters.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

        # ── Pipeline components (DI) ─────────────────────────────────────
        self._audio_capture = AudioCapture(settings)
        self._vad = VoiceActivityDetector()
        self._diarizer = SpeakerDiarizer(settings)
        self._transcriber = WhisperTranscriber(settings)
        self._aligner = TranscriptAligner()
        self._llm_client = LLMClient(settings)
        self._prompt_builder = PromptBuilder()
        self._response_parser = ResponseParser()

        # ── Threading primitives ─────────────────────────────────────────
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._audio_queue: queue.Queue[list[bytes] | None] = queue.Queue()
        self._utterance_queue: queue.Queue[list[Utterance] | None] = queue.Queue()

        # ── Threads ──────────────────────────────────────────────────────
        self._audio_thread: threading.Thread | None = None
        self._diarization_thread: threading.Thread | None = None
        self._analysis_thread: threading.Thread | None = None

        # ── Session state ────────────────────────────────────────────────
        self._state: SessionState | None = None

    # ── Public API ───────────────────────────────────────────────────────

    def start(self, topic: str) -> str:
        """Start a new recording + analysis session.

        Loads all ML models (diarizer, transcriber) and launches the three
        processing threads.

        Args:
            topic: Group discussion topic.

        Returns:
            The ``session_id`` (UUID4 string).

        Raises:
            RuntimeError: If a session is already running, models fail to
                load, or the microphone is unavailable.
        """
        if self._state is not None and self._state.status == "recording":
            raise RuntimeError("A session is already running")

        session_id = str(uuid.uuid4())
        now = datetime.now()

        with self._state_lock:
            self._state = SessionState(
                session_id=session_id,
                topic=topic,
                status="recording",
                started_at=now,
            )

        self._stop_event.clear()

        # ── Load models with clear error messages ────────────────────────
        try:
            self._diarizer.load_model()
        except Exception as exc:
            self._set_error(f"Diarization model failed to load: {exc}")
            raise RuntimeError(
                "Failed to load pyannote diarization model. "
                "Ensure HF_TOKEN is set correctly in .env and you have "
                "accepted BOTH model licenses AND the community one at:\n"
                "1. https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                "2. https://huggingface.co/pyannote/segmentation-3.0\n"
                "3. https://huggingface.co/pyannote/speaker-diarization-community-1"
            ) from exc

        try:
            self._transcriber.load_model()
        except Exception as exc:
            self._set_error(f"Transcription model failed to load: {exc}")
            raise RuntimeError(
                f"Failed to load Whisper model "
                f"({self._settings.WHISPER_MODEL_SIZE}): {exc}"
            ) from exc

        try:
            self._llm_client.initialize()
        except Exception as exc:
            self._set_error(f"LLM client initialization failed: {exc}")
            raise RuntimeError(
                f"Failed to initialize LLM client: {exc}. "
                f"Check LLM_API_KEY and LLM_PROVIDER in .env."
            ) from exc

        # ── Launch threads ───────────────────────────────────────────────
        self._audio_thread = threading.Thread(
            target=self._audio_loop, name="audio_thread", daemon=True
        )
        self._diarization_thread = threading.Thread(
            target=self._diarization_loop, name="diarization_thread", daemon=True
        )
        self._analysis_thread = threading.Thread(
            target=self._analysis_loop, name="analysis_thread", daemon=True
        )

        self._audio_thread.start()
        self._diarization_thread.start()
        self._analysis_thread.start()

        logger.info("Session %s started — topic=%r", session_id, topic)
        return session_id

    def stop(self) -> SessionState:
        """Stop the running session and return the final state.

        Signals all threads to stop, joins them, saves a report to
        ``reports/``, and returns a deep copy of the final ``SessionState``.

        Returns:
            A deep copy of the completed session state.
        """
        logger.info("Stopping session…")
        self._stop_event.set()

        # Stop audio capture first
        try:
            self._audio_capture.stop_stream()
        except OSError:
            logger.warning("Audio stream already closed or unavailable")

        # Push sentinels so blocked consumers unblock
        self._audio_queue.put(_SENTINEL)
        self._utterance_queue.put(_SENTINEL)

        # Join threads with a timeout
        for t in (self._audio_thread, self._diarization_thread, self._analysis_thread):
            if t is not None and t.is_alive():
                t.join(timeout=10.0)

        with self._state_lock:
            if self._state is not None:
                self._state.status = "stopped"
                elapsed = 0.0
                if self._state.started_at is not None:
                    elapsed = (datetime.now() - self._state.started_at).total_seconds()
                self._state.elapsed_seconds = elapsed
            state = self._state.model_copy(deep=True) if self._state else SessionState(
                session_id="unknown", status="stopped"
            )

        logger.info("Session stopped — %d utterances captured", len(state.utterances))

        # Generate and save the post-session report
        self._save_report(state)

        return state

    def get_state(self) -> SessionState:
        """Return a thread-safe deep copy of the current session state.

        Returns:
            A snapshot of the ``SessionState`` at call time.
        """
        with self._state_lock:
            if self._state is None:
                return SessionState(session_id="", status="idle")
            return self._state.model_copy(deep=True)

    def get_latest_utterances(self, since_index: int) -> list[Utterance]:
        """Return new utterances since a given index.

        Used by the UI for polling.

        Args:
            since_index: Return utterances starting from this index.

        Returns:
            List of new utterances (may be empty).
        """
        with self._state_lock:
            if self._state is None:
                return []
            return list(self._state.utterances[since_index:])

    # ── Thread 1: Audio capture → VAD → buffer accumulation ─────────────

    def _audio_loop(self) -> None:
        """Capture mic audio, filter with VAD, and push 12-second buffers."""
        sample_rate = self._settings.SAMPLE_RATE
        chunk_duration_ms = self._settings.CHUNK_DURATION_MS
        batch_seconds = self._settings.DIARIZATION_BATCH_SECONDS

        frames_per_chunk = int(sample_rate * chunk_duration_ms / 1000)
        chunks_per_buffer = int(batch_seconds * 1000 / chunk_duration_ms)
        overlap_chunks = int(chunks_per_buffer * _BUFFER_OVERLAP_RATIO)

        frame_buffer: list[bytes] = []
        overlap_carry: list[bytes] = []

        def on_audio_chunk(pcm_bytes: bytes) -> None:
            """Callback invoked by AudioCapture for each chunk."""
            validated = VoiceActivityDetector.validate_frame(
                pcm_bytes, sample_rate, chunk_duration_ms
            )
            if self._vad.is_speech(validated, sample_rate):
                frame_buffer.append(pcm_bytes)

        try:
            self._audio_capture.start_stream(on_audio_chunk)

            while not self._stop_event.is_set():
                if len(frame_buffer) >= chunks_per_buffer:
                    buffer_frames = list(overlap_carry) + frame_buffer[:chunks_per_buffer]
                    overlap_carry = frame_buffer[
                        chunks_per_buffer - overlap_chunks : chunks_per_buffer
                    ]
                    frame_buffer[:chunks_per_buffer] = []

                    self._audio_queue.put(buffer_frames)
                else:
                    time.sleep(0.05)

        except OSError as exc:
            msg = f"Audio device error: {exc}"
            logger.error(msg)
            self._set_error(msg)
        except Exception as exc:
            msg = f"Audio thread fatal error: {exc}"
            logger.exception(msg)
            self._set_error(msg)
        finally:
            logger.info("Audio thread exiting")

    # ── Thread 2: Diarization + Transcription ────────────────────────────

    def _diarization_loop(self) -> None:
        """Consume audio buffers, run diarization + transcription, produce Utterances."""
        sample_rate = self._settings.SAMPLE_RATE

        try:
            while not self._stop_event.is_set():
                try:
                    buffer_frames = self._audio_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                if buffer_frames is _SENTINEL:
                    break

                try:
                    audio_array = self._pcm_frames_to_float32(buffer_frames)
                    diar_segments = self._diarizer.diarize(audio_array, sample_rate)
                    trans_segments = self._transcriber.transcribe(audio_array, sample_rate)
                    utterances = self._aligner.align(diar_segments, trans_segments)

                    if utterances:
                        with self._state_lock:
                            if self._state is not None:
                                self._state.utterances.extend(utterances)
                        self._utterance_queue.put(utterances)

                except (RuntimeError, ValueError, TypeError) as exc:
                    logger.error(
                        "Diarization failed on buffer (%d frames) — skipping: %s",
                        len(buffer_frames),
                        exc,
                    )
                    # Continue processing — do not crash the thread

        except Exception as exc:
            msg = f"Diarization thread fatal error: {exc}"
            logger.exception(msg)
            self._set_error(msg)
        finally:
            logger.info("Diarization thread exiting")

    # ── Thread 3: LLM Analysis ───────────────────────────────────────────

    def _analysis_loop(self) -> None:
        """Accumulate utterances into word buffer, trigger LLM at word threshold."""
        batch_word_count = self._settings.LLM_BATCH_WORD_COUNT

        try:
            while not self._stop_event.is_set():
                try:
                    new_utterances = self._utterance_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                if new_utterances is _SENTINEL:
                    break

                with self._state_lock:
                    if self._state is not None:
                        self._state.word_buffer.extend(new_utterances)

                with self._state_lock:
                    if self._state is None:
                        continue
                    total_words = sum(
                        len(u.text.split()) for u in self._state.word_buffer
                    )

                if total_words >= batch_word_count:
                    self._run_llm_batch()

            # Process any remaining words on shutdown
            with self._state_lock:
                remaining = self._state.word_buffer if self._state else []
            if remaining:
                self._run_llm_batch()

        except Exception as exc:
            msg = f"Analysis thread fatal error: {exc}"
            logger.exception(msg)
            self._set_error(msg)
        finally:
            logger.info("Analysis thread exiting")

    def _run_llm_batch(self) -> None:
        """Execute one LLM analysis batch from the word buffer."""
        with self._state_lock:
            if self._state is None:
                return
            batch_utterances = list(self._state.word_buffer)
            batch_number = self._state.batch_count + 1
            elapsed = 0.0
            if self._state.started_at is not None:
                elapsed = (datetime.now() - self._state.started_at).total_seconds()
            topic = self._state.topic
            prev_scorecard = self._state.scorecard

        prev_scores_dict = (
            prev_scorecard.model_dump() if prev_scorecard is not None else None
        )

        try:
            system_prompt, user_prompt = self._prompt_builder.build_batch_prompt(
                utterances=batch_utterances,
                topic=topic,
                batch_number=batch_number,
                elapsed_seconds=elapsed,
                previous_scores=prev_scores_dict,
            )

            raw_response = self._llm_client.complete(system_prompt, user_prompt)
            parsed = self._response_parser.parse(raw_response)

            if parsed is not None:
                merged = self._response_parser.merge_with_previous(
                    parsed, prev_scorecard
                )

                with self._state_lock:
                    if self._state is not None:
                        self._state.scorecard = merged
                        self._state.batch_count = batch_number
                        self._state.word_buffer.clear()
                        self._update_speaker_stats(batch_utterances, merged)

                logger.info("LLM batch #%d processed successfully", batch_number)
            else:
                logger.warning(
                    "LLM batch #%d returned unparseable response — "
                    "keeping word_buffer for next attempt",
                    batch_number,
                )

        except (ConnectionError, TimeoutError, RuntimeError) as exc:
            logger.error(
                "LLM batch #%d failed (%s) — keeping word_buffer for retry",
                batch_number,
                exc,
            )
        except Exception as exc:
            logger.exception(
                "LLM batch #%d unexpected error — keeping word_buffer",
                batch_number,
            )

    # ── Error state helper ───────────────────────────────────────────────

    def _set_error(self, message: str) -> None:
        """Set the session state to ``error`` with a descriptive message.

        Thread-safe.  Used by thread loops to surface fatal errors to the UI.

        Args:
            message: Human-readable error description.
        """
        with self._state_lock:
            if self._state is not None:
                self._state.status = "error"
                self._state.error_message = message
        logger.error("Session error: %s", message)

    # ── Speaker stats computation ────────────────────────────────────────

    def _update_speaker_stats(
        self,
        utterances: list[Utterance],
        scorecard: ScorecardBatch,
    ) -> None:
        """Update per-speaker running statistics from a completed batch.

        Must be called while holding ``_state_lock``.

        Args:
            utterances: The utterances that were analyzed in this batch.
            scorecard: The merged scorecard result.
        """
        if self._state is None:
            return

        eval_map = {s.speaker_id: s for s in scorecard.speakers}

        for utt in utterances:
            sid = utt.speaker_id
            if sid not in self._state.speaker_stats:
                self._state.speaker_stats[sid] = SpeakerStats(speaker_id=sid)

            stats = self._state.speaker_stats[sid]
            stats.total_words += len(utt.text.split())
            stats.total_duration_seconds += utt.end_time - utt.start_time
            stats.turn_count += 1
            if utt.is_interruption:
                stats.interruption_count += 1

            if sid in eval_map:
                stats.latest_scorecard = eval_map[sid]

    # ── Post-session report ──────────────────────────────────────────────

    @staticmethod
    def _save_report(state: SessionState) -> Path | None:
        """Generate and save a JSON report to ``reports/``.

        Args:
            state: The final session state.

        Returns:
            Path to the saved report file, or None on failure.
        """
        try:
            _REPORTS_DIR.mkdir(parents=True, exist_ok=True)

            # Build the report dict
            total_words = sum(len(u.text.split()) for u in state.utterances)
            total_interruptions = sum(
                1 for u in state.utterances if u.is_interruption
            )

            report = {
                "session_id": state.session_id,
                "topic": state.topic,
                "duration_seconds": round(state.elapsed_seconds, 2),
                "total_words": total_words,
                "total_utterances": len(state.utterances),
                "interruption_count": total_interruptions,
                "speaker_stats": {
                    sid: stats.model_dump()
                    for sid, stats in state.speaker_stats.items()
                },
                "final_scorecard": (
                    state.scorecard.model_dump() if state.scorecard else None
                ),
                "full_transcript": [
                    {
                        "speaker_id": u.speaker_id,
                        "start": u.start_time,
                        "end": u.end_time,
                        "text": u.text,
                    }
                    for u in state.utterances
                ],
            }

            report_path = _REPORTS_DIR / f"gd_report_{state.session_id}.json"
            report_path.write_text(
                json.dumps(report, indent=2, default=str),
                encoding="utf-8",
            )

            logger.info("Report saved to %s", report_path)
            return report_path

        except (OSError, TypeError, ValueError) as exc:
            logger.error("Failed to save report: %s", exc)
            return None

    # ── Utility ──────────────────────────────────────────────────────────

    @staticmethod
    def _pcm_frames_to_float32(frames: list[bytes]) -> np.ndarray:
        """Convert a list of raw 16-bit PCM byte frames to a float32 numpy array.

        Args:
            frames: List of raw PCM byte chunks (16-bit signed, little-endian, mono).

        Returns:
            1-D float32 numpy array normalised to [-1.0, 1.0].
        """
        raw = b"".join(frames)
        sample_count = len(raw) // _BYTES_PER_SAMPLE
        samples = struct.unpack(f"<{sample_count}h", raw[:sample_count * _BYTES_PER_SAMPLE])
        arr = np.array(samples, dtype=np.float32)
        arr /= 32768.0
        return arr
