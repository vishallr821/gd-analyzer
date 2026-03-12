"""Tests for core.orchestrator — SessionOrchestrator with mocked externals.

Heavy dependencies (pyaudio, pyannote, faster_whisper, torch) are stubbed
in sys.modules BEFORE the orchestrator is imported so test collection works
without those packages installed.
"""

from __future__ import annotations

import json
import sys
import time
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

# ── Stub out heavy native modules BEFORE importing the orchestrator ──────────
_STUBS = {
    "torch": {},
    "pyannote": {},
    "pyannote.audio": {},
    "faster_whisper": {},
}

# pyaudio needs specific constants that audio_capture.py references at import
_pyaudio_stub = ModuleType("pyaudio")
_pyaudio_stub.paInt16 = 8  # type: ignore[attr-defined]  # Real value in pyaudio
_pyaudio_stub.PyAudio = MagicMock  # type: ignore[attr-defined]

if "pyaudio" not in sys.modules:
    sys.modules["pyaudio"] = _pyaudio_stub

for _mod_name, _attrs in _STUBS.items():
    if _mod_name not in sys.modules:
        _stub = ModuleType(_mod_name)
        for _k, _v in _attrs.items():
            setattr(_stub, _k, _v)
        sys.modules[_mod_name] = _stub

# NOW it is safe to import the orchestrator and its transitive deps.
from core.orchestrator import SessionOrchestrator  # noqa: E402
from models.schemas import (  # noqa: E402
    ScorecardBatch,
    SessionState,
    Settings,
    SpeakerEvaluation,
    SpeakerScores,
    Utterance,
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_mock_settings() -> MagicMock:
    """Create a mock Settings object with all required fields."""
    s = MagicMock(spec=Settings)
    s.SAMPLE_RATE = 16000
    s.CHUNK_DURATION_MS = 30
    s.DIARIZATION_BATCH_SECONDS = 12
    s.LLM_BATCH_WORD_COUNT = 10  # Low threshold for testing
    s.WHISPER_MODEL_SIZE = "base"
    s.HF_TOKEN = "test-token"
    s.LLM_API_KEY = "test-key"
    s.LLM_PROVIDER = "openai"
    return s


def _make_mock_utterances(word_count: int = 5) -> list[Utterance]:
    """Create a list of mock utterances with a given total word count."""
    text = " ".join(["word"] * word_count)
    return [
        Utterance(
            speaker_id="SPEAKER_00",
            text=text,
            start_time=0.0,
            end_time=3.0,
            confidence=0.9,
            is_interruption=False,
        ),
    ]


def _make_mock_scorecard_batch() -> ScorecardBatch:
    """Create a valid ScorecardBatch for testing."""
    return ScorecardBatch(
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
                feedback="Good performance.",
                word_count=50,
            ),
        ],
        session_summary="Decent discussion.",
        dominant_speaker_id="SPEAKER_00",
        topic_coherence_score=7.0,
    )


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def orchestrator() -> SessionOrchestrator:
    """Create a SessionOrchestrator with fully mocked pipeline components."""
    settings = _make_mock_settings()

    with (
        patch("core.orchestrator.AudioCapture") as mock_ac,
        patch("core.orchestrator.VoiceActivityDetector") as mock_vad,
        patch("core.orchestrator.SpeakerDiarizer") as mock_diar,
        patch("core.orchestrator.WhisperTranscriber") as mock_trans,
        patch("core.orchestrator.TranscriptAligner") as mock_align,
        patch("core.orchestrator.LLMClient") as mock_llm,
        patch("core.orchestrator.PromptBuilder") as mock_pb,
        patch("core.orchestrator.ResponseParser") as mock_rp,
    ):
        orch = SessionOrchestrator(settings)

    return orch


# ── Tests ────────────────────────────────────────────────────────────────────


class TestStartStop:
    """Tests for start() and stop() lifecycle."""

    def test_start_sets_status_recording(self, orchestrator: SessionOrchestrator) -> None:
        """start() should set status to 'recording' and return a session_id."""
        orchestrator._diarizer.load_model = MagicMock()
        orchestrator._transcriber.load_model = MagicMock()
        orchestrator._llm_client.initialize = MagicMock()
        orchestrator._audio_capture.start_stream = MagicMock()
        orchestrator._audio_capture.stop_stream = MagicMock()

        session_id = orchestrator.start("Test Topic")

        assert isinstance(session_id, str)
        assert len(session_id) > 0

        state = orchestrator.get_state()
        assert state.status == "recording"
        assert state.topic == "Test Topic"
        assert state.session_id == session_id

        # Clean up
        orchestrator.stop()

    def test_stop_sets_status_stopped(self, orchestrator: SessionOrchestrator) -> None:
        """stop() should set status to 'stopped' and return a SessionState."""
        orchestrator._diarizer.load_model = MagicMock()
        orchestrator._transcriber.load_model = MagicMock()
        orchestrator._llm_client.initialize = MagicMock()
        orchestrator._audio_capture.start_stream = MagicMock()
        orchestrator._audio_capture.stop_stream = MagicMock()

        orchestrator.start("Test Topic")
        final_state = orchestrator.stop()

        assert isinstance(final_state, SessionState)
        assert final_state.status == "stopped"
        assert final_state.elapsed_seconds >= 0

    def test_get_state_returns_deep_copy(self, orchestrator: SessionOrchestrator) -> None:
        """get_state() should return an independent copy, not a reference."""
        orchestrator._diarizer.load_model = MagicMock()
        orchestrator._transcriber.load_model = MagicMock()
        orchestrator._llm_client.initialize = MagicMock()
        orchestrator._audio_capture.start_stream = MagicMock()
        orchestrator._audio_capture.stop_stream = MagicMock()

        orchestrator.start("Deep Copy Test")

        state1 = orchestrator.get_state()
        state2 = orchestrator.get_state()

        assert state1.session_id == state2.session_id
        assert state1 is not state2

        orchestrator.stop()


class TestWordBufferAccumulation:
    """Tests for word buffer logic triggering LLM calls."""

    def test_llm_triggered_at_word_threshold(
        self, orchestrator: SessionOrchestrator
    ) -> None:
        """When word_buffer reaches LLM_BATCH_WORD_COUNT, _run_llm_batch fires."""
        orchestrator._diarizer.load_model = MagicMock()
        orchestrator._transcriber.load_model = MagicMock()
        orchestrator._llm_client.initialize = MagicMock()
        orchestrator._audio_capture.start_stream = MagicMock()
        orchestrator._audio_capture.stop_stream = MagicMock()

        mock_scorecard = _make_mock_scorecard_batch()
        orchestrator._llm_client.complete = MagicMock(
            return_value=json.dumps(mock_scorecard.model_dump())
        )
        orchestrator._response_parser.parse = MagicMock(return_value=mock_scorecard)
        orchestrator._response_parser.merge_with_previous = MagicMock(
            return_value=mock_scorecard
        )
        orchestrator._prompt_builder.build_batch_prompt = MagicMock(
            return_value=("system", "user")
        )

        orchestrator.start("LLM Trigger Test")

        # Manually inject utterances into word_buffer to exceed threshold (10 words)
        utterances = _make_mock_utterances(word_count=15)
        with orchestrator._state_lock:
            orchestrator._state.word_buffer.extend(utterances)

        # Manually trigger LLM batch
        orchestrator._run_llm_batch()

        # LLM should have been called
        orchestrator._llm_client.complete.assert_called_once()
        orchestrator._response_parser.parse.assert_called_once()

        # Word buffer should be cleared and scorecard updated
        with orchestrator._state_lock:
            assert len(orchestrator._state.word_buffer) == 0
            assert orchestrator._state.scorecard is not None
            assert orchestrator._state.batch_count == 1

        orchestrator.stop()


class TestErrorResilience:
    """Tests for error handling in threaded loops."""

    def test_diarization_failure_does_not_crash_thread(
        self, orchestrator: SessionOrchestrator
    ) -> None:
        """A diarization error on one buffer should not stop the thread."""
        orchestrator._diarizer.load_model = MagicMock()
        orchestrator._transcriber.load_model = MagicMock()
        orchestrator._llm_client.initialize = MagicMock()
        orchestrator._audio_capture.start_stream = MagicMock()
        orchestrator._audio_capture.stop_stream = MagicMock()

        # Make diarizer raise on first call, succeed on second
        call_count = 0

        def diarize_side_effect(audio, sr):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("Simulated diarization failure")
            return []

        orchestrator._diarizer.diarize = MagicMock(side_effect=diarize_side_effect)
        orchestrator._transcriber.transcribe = MagicMock(return_value=[])
        orchestrator._aligner.align = MagicMock(return_value=[])

        orchestrator.start("Error Test")

        # Push two buffers — first should fail, second should succeed
        fake_frames = [b"\x00\x00" * 480] * 10  # Fake PCM frames
        orchestrator._audio_queue.put(fake_frames)
        orchestrator._audio_queue.put(fake_frames)

        # Give diarization thread time to process both
        time.sleep(1.0)

        # The thread should still be alive after the first failure
        assert orchestrator._diarization_thread is not None
        assert orchestrator._diarization_thread.is_alive()

        # Diarizer should have been called twice (once failed, once succeeded)
        assert call_count == 2

        orchestrator.stop()

    def test_llm_failure_keeps_word_buffer(
        self, orchestrator: SessionOrchestrator
    ) -> None:
        """If LLM call fails, word_buffer should be preserved for retry."""
        orchestrator._diarizer.load_model = MagicMock()
        orchestrator._transcriber.load_model = MagicMock()
        orchestrator._llm_client.initialize = MagicMock()
        orchestrator._audio_capture.start_stream = MagicMock()
        orchestrator._audio_capture.stop_stream = MagicMock()

        orchestrator._llm_client.complete = MagicMock(
            side_effect=RuntimeError("LLM API down")
        )
        orchestrator._prompt_builder.build_batch_prompt = MagicMock(
            return_value=("system", "user")
        )

        orchestrator.start("LLM Fail Test")

        # Inject utterances into word buffer
        utterances = _make_mock_utterances(word_count=15)
        with orchestrator._state_lock:
            orchestrator._state.word_buffer.extend(utterances)

        # Attempt LLM batch — should fail but not crash
        orchestrator._run_llm_batch()

        # Word buffer should be PRESERVED (not cleared)
        with orchestrator._state_lock:
            assert len(orchestrator._state.word_buffer) > 0
            assert orchestrator._state.scorecard is None
            assert orchestrator._state.batch_count == 0

        orchestrator.stop()


class TestGetLatestUtterances:
    """Tests for polling interface."""

    def test_returns_new_utterances_since_index(
        self, orchestrator: SessionOrchestrator
    ) -> None:
        """get_latest_utterances returns only utterances after the given index."""
        orchestrator._diarizer.load_model = MagicMock()
        orchestrator._transcriber.load_model = MagicMock()
        orchestrator._llm_client.initialize = MagicMock()
        orchestrator._audio_capture.start_stream = MagicMock()
        orchestrator._audio_capture.stop_stream = MagicMock()

        orchestrator.start("Poll Test")

        # Inject 3 utterances
        utts = [
            Utterance(
                speaker_id="SPEAKER_00", text=f"Utt {i}",
                start_time=float(i), end_time=float(i + 1),
            )
            for i in range(3)
        ]
        with orchestrator._state_lock:
            orchestrator._state.utterances.extend(utts)

        # Poll from index 0 → all 3
        result = orchestrator.get_latest_utterances(0)
        assert len(result) == 3

        # Poll from index 2 → only the last one
        result = orchestrator.get_latest_utterances(2)
        assert len(result) == 1
        assert result[0].text == "Utt 2"

        # Poll from index 3 → empty
        result = orchestrator.get_latest_utterances(3)
        assert len(result) == 0

        orchestrator.stop()
