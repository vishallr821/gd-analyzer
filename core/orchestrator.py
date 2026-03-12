"""SessionOrchestrator — threaded pipeline connecting audio capture to LLM analysis.

Threading model:
    Thread 1 (audio)       : AudioCapture → VAD → pushes 25s buffers to audio_queue.
    Thread 2 (diarization) : Consumes audio buffers → diarize + transcribe → utterance_queue.
    Thread 3 (analysis)    : Accumulates utterances → triggers LLM at word threshold.
    Thread 4 (vision)      : Camera → MediaPipe → face tracking → VisionMetrics.

Thread 4 is fully optional — if the camera is unavailable or vision is
disabled in settings, the audio pipeline continues normally.  Vision
failures never block or crash the audio threads.

All shared state access is guarded by a ``threading.Lock``.  Inter-thread
communication uses ``queue.Queue``.
"""

from __future__ import annotations

import collections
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
from analysis.scorer import ResponseParser, merge_vision_scores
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

from utils.audio_utils import text_similarity

# Sentinel value pushed to queues to signal shutdown.
_SENTINEL = None

# Bytes per sample for 16-bit PCM mono audio.
_BYTES_PER_SAMPLE = 2

# Text similarity threshold for cross-buffer deduplication.
_DEDUP_SIMILARITY_THRESHOLD = 0.85

# Reports directory (auto-created)
_REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

# Speaker colour palette for annotated camera frames (BGR).
_SPEAKER_COLORS: dict[str, tuple[int, int, int]] = {
    "Speaker_A": (255, 100, 100),
    "Speaker_B": (100, 255, 100),
    "Speaker_C": (100, 100, 255),
    "Speaker_D": (255, 255, 100),
    "Speaker_E": (255, 100, 255),
    "Speaker_F": (100, 255, 255),
    "Speaker_G": (200, 200, 100),
    "Speaker_H": (200, 100, 200),
}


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

        # ── Vision (Thread 4, optional) ──────────────────────────────────
        self._camera: object | None = None
        self._face_tracker: object | None = None
        self._speaker_mapper: object | None = None
        self._metrics_extractor: object | None = None
        self._vision_scorer: object | None = None
        if settings.VISION_ENABLED:
            try:
                from vision.capture import CameraCapture
                from vision.face_tracker import FaceTracker
                from vision.metrics_extractor import VisionMetricsExtractor
                from vision.speaker_mapper import SpeakerFaceMapper
                from vision.vision_scorer import VisionScorer

                self._camera = CameraCapture(
                    device_index=settings.VISION_CAMERA_DEVICE_INDEX,
                    fps=settings.VISION_FPS,
                )
                self._face_tracker = FaceTracker(
                    max_faces=settings.VISION_MAX_FACES,
                    eye_contact_yaw_threshold=settings.VISION_EYE_CONTACT_YAW_THRESHOLD,
                    eye_contact_pitch_threshold=settings.VISION_EYE_CONTACT_PITCH_THRESHOLD,
                )
                self._speaker_mapper = SpeakerFaceMapper()
                self._metrics_extractor = VisionMetricsExtractor(
                    eye_contact_yaw=settings.VISION_EYE_CONTACT_YAW_THRESHOLD,
                    eye_contact_pitch=settings.VISION_EYE_CONTACT_PITCH_THRESHOLD,
                    smile_mouth_threshold=settings.VISION_SMILE_MOUTH_THRESHOLD,
                    smile_eye_threshold=settings.VISION_SMILE_EYE_THRESHOLD,
                    attention_yaw_limit=settings.VISION_ATTENTION_YAW_LIMIT,
                    nod_min_pitch=settings.VISION_NOD_MIN_PITCH,
                    nod_min_distance=settings.VISION_NOD_MIN_DISTANCE,
                    nod_min_prominence=settings.VISION_NOD_MIN_PROMINENCE,
                )
                self._vision_scorer = VisionScorer(
                    weight_eye=settings.VISION_SCORE_WEIGHT_EYE_CONTACT,
                    weight_stability=settings.VISION_SCORE_WEIGHT_STABILITY,
                    weight_listening=settings.VISION_SCORE_WEIGHT_LISTENING,
                    weight_expression=settings.VISION_SCORE_WEIGHT_EXPRESSION,
                    weight_presence=settings.VISION_SCORE_WEIGHT_PRESENCE,
                    fps=settings.VISION_FPS,
                )
            except ImportError as exc:
                logger.warning(
                    "Vision dependencies not installed — vision disabled: %s", exc
                )

        # ── Threading primitives ─────────────────────────────────────────
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._audio_queue: queue.Queue[list[bytes] | None] = queue.Queue()
        self._utterance_queue: queue.Queue[list[Utterance] | None] = queue.Queue()

        # ── Threads ──────────────────────────────────────────────────────
        self._audio_thread: threading.Thread | None = None
        self._diarization_thread: threading.Thread | None = None
        self._analysis_thread: threading.Thread | None = None
        self._vision_thread: threading.Thread | None = None

        # ── Session state ────────────────────────────────────────────────
        self._state: SessionState | None = None

        # ── Cross-buffer deduplication state ───────────────────────────────
        self._last_committed_end: float = 0.0
        self._global_buffer_offset: float = 0.0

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

        # ── Thread 4: Vision (optional — camera failure is non-fatal) ────
        if self._camera is not None and self._face_tracker is not None:
            try:
                from vision.capture import CameraCapture

                camera: CameraCapture = self._camera  # type: ignore[assignment]
                camera_ok = camera.start()
                if camera_ok:
                    self._vision_thread = threading.Thread(
                        target=self._vision_worker,
                        name="vision_thread",
                        daemon=True,
                    )
                    self._vision_thread.start()
                    with self._state_lock:
                        if self._state is not None:
                            self._state.camera_available = True
                    logger.info("Thread 4 (vision) started")
                else:
                    logger.warning("Camera unavailable — vision module disabled")
            except Exception as exc:
                logger.warning("Vision thread failed to start: %s", exc)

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

        # Stop camera if running
        if self._camera is not None:
            try:
                self._camera.stop()  # type: ignore[union-attr]
            except Exception:
                logger.debug("Camera stop error (non-critical)")

        # Push sentinels so blocked consumers unblock
        self._audio_queue.put(_SENTINEL)
        self._utterance_queue.put(_SENTINEL)

        # Join threads with a timeout
        for t in (
            self._audio_thread,
            self._diarization_thread,
            self._analysis_thread,
            self._vision_thread,
        ):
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

    # ── Thread 1: Audio capture → buffer accumulation → VAD gate ────────

    def _audio_loop(self) -> None:
        """Capture mic audio, accumulate 25-second buffers, gate with VAD.

        Collects ALL frames (speech + silence) to give Whisper complete
        context.  Uses VAD only as a buffer-level gate: if less than 15%
        of the buffer is speech, the entire buffer is skipped.

        Uses a fixed 3-second tail_buffer (deque) to carry overlap from the
        previous buffer into the next one, preventing word-boundary drops.
        """
        sample_rate = self._settings.SAMPLE_RATE
        chunk_duration_ms = self._settings.CHUNK_DURATION_MS
        batch_seconds = self._settings.DIARIZATION_BATCH_SECONDS
        overlap_seconds = self._settings.BUFFER_OVERLAP_SECONDS

        frames_per_chunk = int(sample_rate * chunk_duration_ms / 1000)
        chunks_per_buffer = int(batch_seconds * 1000 / chunk_duration_ms)
        overlap_chunks = int(overlap_seconds * 1000 / chunk_duration_ms)

        # Minimum speech ratio to send a buffer (15%)
        min_speech_ratio = 0.15

        frame_buffer: list[bytes] = []
        # Deque holds the last `overlap_seconds` worth of frames from the
        # previous buffer — prepended to the next buffer for context.
        tail_buffer: collections.deque[bytes] = collections.deque(maxlen=overlap_chunks)

        def on_audio_chunk(pcm_bytes: bytes) -> None:
            """Callback invoked by AudioCapture for each chunk.

            Collects ALL frames — no per-frame VAD filtering.
            """
            validated = VoiceActivityDetector.validate_frame(
                pcm_bytes, sample_rate, chunk_duration_ms
            )
            frame_buffer.append(validated)

        try:
            self._audio_capture.start_stream(on_audio_chunk)

            while not self._stop_event.is_set():
                if len(frame_buffer) >= chunks_per_buffer:
                    # Grab the current batch
                    batch = frame_buffer[:chunks_per_buffer]

                    # VAD buffer-level gate: skip if < 15% speech
                    ratio = self._vad.speech_ratio(batch, sample_rate)
                    if ratio < min_speech_ratio:
                        logger.debug(
                            "Skipping buffer — speech ratio %.1f%% (below %.0f%% threshold)",
                            ratio * 100, min_speech_ratio * 100,
                        )
                        del frame_buffer[:chunks_per_buffer]
                        continue

                    # Prepend overlap from previous buffer
                    buffer_frames = list(tail_buffer) + batch

                    # Populate tail_buffer with last overlap_chunks from this batch
                    tail_buffer.clear()
                    tail_start = max(0, chunks_per_buffer - overlap_chunks)
                    for f in batch[tail_start:]:
                        tail_buffer.append(f)

                    # Remove consumed frames
                    del frame_buffer[:chunks_per_buffer]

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
        """Consume audio buffers, run diarization + transcription, produce Utterances.

        Each buffer includes a 3-second overlap from the previous buffer.
        The overlap_seconds offset is applied to timestamps so they remain
        globally accurate.  Cross-buffer deduplication removes near-identical
        utterances from the overlap window.
        """
        sample_rate = self._settings.SAMPLE_RATE
        overlap_seconds = float(self._settings.BUFFER_OVERLAP_SECONDS)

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

                    # ── SILENCE GATE ──────────────────────────────────────────────
                    rms = np.sqrt(np.mean(audio_array.astype(np.float32) ** 2))
                    if rms < 0.002:
                        logger.debug("Buffer RMS=%.5f — skipping silent buffer", rms)
                        # Advance global offset by the skipped duration (minus overlap)
                        buffer_duration = len(audio_array) / sample_rate
                        new_audio_duration = buffer_duration - overlap_seconds
                        self._global_buffer_offset += max(0.0, new_audio_duration)
                        continue

                    # ── DURATION GATE ─────────────────────────────────────────────
                    duration = len(audio_array) / sample_rate
                    if duration < 3.0:
                        logger.debug("Buffer too short (%.1fs) — skipping", duration)
                        buffer_duration = len(audio_array) / sample_rate
                        new_audio_duration = buffer_duration - overlap_seconds
                        self._global_buffer_offset += max(0.0, new_audio_duration)
                        continue

                    # Compute the global offset for this buffer.
                    current_offset = self._global_buffer_offset

                    # ── PROCEED WITH DIARIZATION + TRANSCRIPTION ──────────────────
                    diar_segments = self._diarizer.diarize(
                        audio_array, sample_rate,
                        offset_seconds=current_offset,
                    )
                    
                    if not diar_segments:
                        logger.debug("No diarization segments returned — skipping Whisper")
                        # Advance global offset by the duration
                        buffer_duration = len(audio_array) / sample_rate
                        new_audio_duration = buffer_duration - overlap_seconds
                        self._global_buffer_offset += max(0.0, new_audio_duration)
                        continue

                    trans_segments = self._transcriber.transcribe(
                        audio_array, sample_rate,
                        offset_seconds=current_offset,
                    )
                    
                    if not trans_segments:
                        logger.debug("Whisper returned no segments")
                        # Advance global offset
                        buffer_duration = len(audio_array) / sample_rate
                        new_audio_duration = buffer_duration - overlap_seconds
                        self._global_buffer_offset += max(0.0, new_audio_duration)
                        continue

                    utterances = self._aligner.align(diar_segments, trans_segments)

                    # Deduplicate cross-buffer overlap
                    utterances = self._deduplicate_utterances(utterances)

                    if utterances:
                        with self._state_lock:
                            if self._state is not None:
                                self._state.utterances.extend(utterances)
                        self._utterance_queue.put(utterances)

                        # Feed audio energy to speaker-face mapper (Thread 4)
                        if self._speaker_mapper is not None:
                            try:
                                from vision.speaker_mapper import SpeakerFaceMapper

                                mapper: SpeakerFaceMapper = self._speaker_mapper  # type: ignore[assignment]
                                for utt in utterances:
                                    # Compute RMS for the utterance's audio segment
                                    local_start = utt.start_time - current_offset
                                    local_end = utt.end_time - current_offset
                                    s_idx = max(0, int(local_start * sample_rate))
                                    e_idx = min(len(audio_array), int(local_end * sample_rate))
                                    if e_idx > s_idx:
                                        seg = audio_array[s_idx:e_idx]
                                        utt_rms = float(np.sqrt(np.mean(seg ** 2)))
                                        mapper.add_audio_energy(
                                            utt.speaker_id, utt.start_time, utt_rms,
                                        )
                            except Exception as exc:
                                logger.debug("Speaker mapper audio feed error: %s", exc)

                    # Advance global offset by the new audio duration
                    # (total buffer minus overlap)
                    buffer_duration = len(audio_array) / sample_rate
                    new_audio_duration = buffer_duration - overlap_seconds
                    self._global_buffer_offset += max(0.0, new_audio_duration)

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

    def _deduplicate_utterances(
        self, new_utterances: list[Utterance]
    ) -> list[Utterance]:
        """Remove near-duplicate utterances from the overlap window.

        Compares new utterances whose start < last_committed_end + 0.2s
        against existing utterances.  If text similarity > 85%, the new
        utterance is skipped (it's a duplicate from the overlap region).

        Args:
            new_utterances: Utterances produced from the latest buffer.

        Returns:
            Filtered list with duplicates removed.
        """
        if not new_utterances:
            return []

        accepted: list[Utterance] = []
        threshold = self._last_committed_end + 0.2

        with self._state_lock:
            existing_texts = (
                [u.text for u in self._state.utterances[-20:]]
                if self._state and self._state.utterances
                else []
            )

        for utt in new_utterances:
            if utt.start_time < threshold and existing_texts:
                # Check if this is a duplicate from the overlap
                is_dup = any(
                    text_similarity(utt.text, ex) > _DEDUP_SIMILARITY_THRESHOLD
                    for ex in existing_texts
                )
                if is_dup:
                    logger.debug(
                        "Dedup: skipping duplicate utterance at %.2fs: %s",
                        utt.start_time,
                        utt.text[:50],
                    )
                    continue

            accepted.append(utt)

        # Update last_committed_end
        if accepted:
            self._last_committed_end = max(
                self._last_committed_end,
                accepted[-1].end_time,
            )

        logger.info(
            "Dedup: %d/%d utterances accepted (last_end=%.2fs)",
            len(accepted),
            len(new_utterances),
            self._last_committed_end,
        )
        return accepted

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

        # ── Gather vision metrics (Thread 4 data, read under lock) ────────
        vision_metrics_dict = None
        if self._metrics_extractor is not None:
            try:
                from vision.metrics_extractor import VisionMetricsExtractor

                extractor: VisionMetricsExtractor = self._metrics_extractor  # type: ignore[assignment]
                vision_metrics_dict = extractor.get_all_metrics()
            except Exception:
                pass  # Vision is supplementary — failures are silent

        try:
            system_prompt, user_prompt = self._prompt_builder.build_batch_prompt(
                utterances=batch_utterances,
                topic=topic,
                batch_number=batch_number,
                elapsed_seconds=elapsed,
                previous_scores=prev_scores_dict,
                vision_metrics=vision_metrics_dict,
            )

            raw_response = self._llm_client.complete(system_prompt, user_prompt)
            parsed = self._response_parser.parse(raw_response)

            if parsed is not None:
                merged = self._response_parser.merge_with_previous(
                    parsed, prev_scorecard
                )

                # Merge vision scores into the scorecard (supplementary)
                if vision_metrics_dict:
                    merged = merge_vision_scores(merged, vision_metrics_dict)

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

    # ── Thread 4: Vision ──────────────────────────────────────────────────

    def _vision_worker(self) -> None:
        """Process camera frames for non-verbal analysis.

        Runs in its own daemon thread.  Exceptions on any individual frame
        are logged and skipped — a bad frame never crashes this thread.

        Updates ``SessionState.vision_metrics`` and
        ``SessionState.latest_annotated_frame`` via ``_state_lock``.
        """
        import cv2

        from vision.capture import CameraCapture
        from vision.face_tracker import FaceTracker
        from vision.schemas import VisionMetrics

        camera: CameraCapture = self._camera  # type: ignore[assignment]
        tracker: FaceTracker = self._face_tracker  # type: ignore[assignment]

        try:
            tracker.initialize()
        except Exception as exc:
            logger.error("FaceTracker initialization failed: %s", exc)
            return

        frame_count = 0
        annotate = self._settings.VISION_ANNOTATE_FRAME
        log_interval = 150  # ~10 s at 15 fps

        while not self._stop_event.is_set():
            try:
                frame = camera.get_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue

                timestamp = time.time()
                snapshots = tracker.process_frame(frame, timestamp)
                frame_count += 1

                # ── Feed mouth data to speaker-face mapper ────────────────
                if self._speaker_mapper is not None:
                    try:
                        from vision.speaker_mapper import SpeakerFaceMapper

                        mapper: SpeakerFaceMapper = self._speaker_mapper  # type: ignore[assignment]
                        for snap in snapshots:
                            mapper.add_face_snapshot(snap)

                        # Update mapping every ~5 seconds
                        mapping_interval = self._settings.VISION_FPS * 5
                        if mapping_interval > 0 and frame_count % mapping_interval == 0:
                            new_map = mapper.update_mapping()
                            if new_map:
                                with self._state_lock:
                                    if self._state is not None:
                                        self._state.face_speaker_map = new_map
                    except Exception as exc:
                        logger.debug("Speaker mapper vision feed error: %s", exc)

                # ── Update VisionMetrics via extractor ───────────────────
                if self._metrics_extractor is not None:
                    try:
                        from vision.metrics_extractor import VisionMetricsExtractor
                        from vision.speaker_mapper import SpeakerFaceMapper as _SFM

                        extractor: VisionMetricsExtractor = self._metrics_extractor  # type: ignore[assignment]

                        # Grab current face-speaker map and recent utterances
                        with self._state_lock:
                            face_map = self._state.face_speaker_map.copy() if self._state else {}
                            recent_utts = list(self._state.utterances[-10:]) if self._state else []

                        for snap in snapshots:
                            speaker_id = face_map.get(snap.face_id)
                            if speaker_id is None:
                                # Before lip-sync mapping, use most recent speaker
                                utts = list(self._state.utterances[-3:]) if self._state else []
                                speaker_id = utts[-1].speaker_id if utts else f"Face_{snap.face_id}"
                            # Check if this speaker is currently talking
                            is_speaking = any(
                                u.speaker_id == speaker_id
                                and abs(u.end_time - snap.timestamp) < 2.0
                                for u in recent_utts
                            )
                            extractor.update(snap, speaker_id, is_speaking)

                        # Sync metrics to SessionState every ~2 seconds
                        metrics_sync_interval = max(1, self._settings.VISION_FPS * 2)
                        if frame_count % metrics_sync_interval == 0:
                            all_metrics = extractor.get_all_metrics()
                            with self._state_lock:
                                if self._state is not None:
                                    self._state.vision_metrics = all_metrics  # type: ignore[assignment]
                    except Exception as exc:
                        logger.debug("Metrics extractor error: %s", exc)

                # ── Annotate frame for Streamlit ─────────────────────────
                if annotate and snapshots:
                    with self._state_lock:
                        fm = self._state.face_speaker_map.copy() if self._state else {}
                    annotated = tracker.annotate_frame(
                        frame, snapshots, fm, _SPEAKER_COLORS,
                    )
                else:
                    annotated = frame

                _, jpeg = cv2.imencode(
                    ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80],
                )

                with self._state_lock:
                    if self._state is not None:
                        self._state.latest_annotated_frame = jpeg.tobytes()

                # ── Periodic logging ─────────────────────────────────────
                if frame_count % log_interval == 0:
                    logger.info(
                        "Vision: %d faces in frame %d",
                        len(snapshots),
                        frame_count,
                    )

            except Exception as exc:
                logger.debug("Vision frame error (skipping): %s", exc)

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
