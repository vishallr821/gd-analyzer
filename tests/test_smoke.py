"""End-to-end smoke test for GD Analyzer.

Simulates a short GD session by feeding fake audio frames into the orchestrator
and mocking the LLM response. Asserts that the session transitions from
recording -> stopped and produces a valid JSON report.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ── Stub out heavy native modules BEFORE importing orchestrator ──────────────
from tests.test_orchestrator import _STUBS, _pyaudio_stub

# These must be stubbed early, just like in test_orchestrator.py
import sys
from types import ModuleType

if "pyaudio" not in sys.modules:
    sys.modules["pyaudio"] = _pyaudio_stub

for _mod_name, _attrs in _STUBS.items():
    if _mod_name not in sys.modules:
        _stub = ModuleType(_mod_name)
        for _k, _v in _attrs.items():
            setattr(_stub, _k, _v)
        sys.modules[_mod_name] = _stub

from core.orchestrator import SessionOrchestrator  # noqa: E402
from models.schemas import Settings, Utterance  # noqa: E402


@pytest.fixture
def mock_settings() -> Settings:
    return Settings(
        LLM_PROVIDER="openai",
        LLM_API_KEY="test-key",
        HF_TOKEN="test-token",
        CHUNK_DURATION_MS=30,
        DIARIZATION_BATCH_SECONDS=1,  # Fast batches for testing
        LLM_BATCH_WORD_COUNT=10,      # Small word threshold
    )


def test_smoke_end_to_end(mock_settings: Settings, tmp_path: Path) -> None:
    """Run a simulated 3-second session producing a JSON report."""

    # 1. We mock the audio capture to yield 3 batches of fake PCM data,
    # then raise an OSError to simulate stream end (which AudioThread handles).
    fake_chunk = b"\x00\x00" * int(16000 * 0.03)  # 30ms of silence

    def mock_start_stream(callback):
        # Fire callback 100 times (3 seconds of audio)
        for _ in range(100):
            callback(fake_chunk)

    # 2. We mock diarization and transcription to produce 1 utterance per batch
    mock_diarize = MagicMock(return_value=[{"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0}])
    mock_transcribe = MagicMock(return_value=[{"start": 0.0, "end": 1.0, "text": "Hello world this is a test"}])
    mock_align = MagicMock(return_value=[
        Utterance(speaker_id="SPEAKER_00", start_time=0.0, end_time=1.0, text="Hello world this is a test")
    ])

    # 3. We mock the LLM Client to return a valid JSON scorecard
    fake_llm_response = json.dumps({
        "speakers": [
            {
                "speaker_id": "SPEAKER_00",
                "display_name": "Speaker 1",
                "behavioral_tags": ["INITIATOR"],
                "scores": {
                    "communication_clarity": 8,
                    "logical_reasoning": 7,
                    "leadership_collaboration": 9,
                    "professionalism": 8,
                    "overall": 8
                },
                "feedback": "Good test",
                "interruption_count": 0,
                "word_count": 6
            }
        ],
        "session_summary": "Simulated session",
        "topic_coherence_score": 9,
        "dominant_speaker_id": "SPEAKER_00"
    })
    mock_llm_complete = MagicMock(return_value=fake_llm_response)

    # 4. Patch everything inside the orchestrator
    with patch("core.orchestrator.AudioCapture") as MockCapture, \
         patch("core.orchestrator.VoiceActivityDetector") as MockVAD, \
         patch("core.orchestrator.SpeakerDiarizer") as MockDiarizer, \
         patch("core.orchestrator.WhisperTranscriber") as MockTranscriber, \
         patch("core.orchestrator.TranscriptAligner") as MockAligner, \
         patch("core.orchestrator.LLMClient") as MockLLM:

        # Setup Mocks
        capture_inst = MockCapture.return_value
        capture_inst.start_stream.side_effect = mock_start_stream

        vad_inst = MockVAD.return_value
        vad_inst.is_speech.return_value = True

        diarizer_inst = MockDiarizer.return_value
        diarizer_inst.diarize.side_effect = mock_diarize

        transcriber_inst = MockTranscriber.return_value
        transcriber_inst.transcribe.side_effect = mock_transcribe

        aligner_inst = MockAligner.return_value
        aligner_inst.align.side_effect = mock_align

        llm_inst = MockLLM.return_value
        llm_inst.complete.side_effect = mock_llm_complete

        # Redirect report saving to tmp_path
        with patch("core.orchestrator._REPORTS_DIR", new=tmp_path):
            
            orch = SessionOrchestrator(mock_settings)
            
            # Start session
            session_id = orch.start(topic="Smoke Test")
            
            # Briefly wait for threads to process the fired callbacks
            import time
            time.sleep(1.0)
            
            # Stop session — this joins all threads and generates report
            final_state = orch.stop()

    # 5. Assertions
    assert final_state.status == "stopped"
    assert final_state.session_id == session_id
    assert final_state.topic == "Smoke Test"
    assert "error" not in final_state.status

    # Check that speech was processed
    assert len(final_state.utterances) > 0
    assert "SPEAKER_00" in final_state.speaker_stats

    # Check LLM scorecard
    assert final_state.scorecard is not None
    assert final_state.scorecard.session_summary == "Simulated session"
    
    # Check that the JSON report file was actually created in _REPORTS_DIR
    report_file = tmp_path / f"gd_report_{session_id}.json"
    assert report_file.exists(), "JSON report was not saved"
    
    with open(report_file, "r") as f:
        data = json.load(f)
        assert data["session_id"] == session_id
        assert "full_transcript" in data
        assert "speaker_stats" in data
