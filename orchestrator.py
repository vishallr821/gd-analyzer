"""Orchestrator — mediates between the UI layer and the core pipeline.

The UI (ui/) must never import from core/ directly. Instead, it uses this
orchestrator as the single entry point to the processing pipeline.
"""

from __future__ import annotations

from analysis.llm_client import LLMClient
from analysis.prompt_builder import PromptBuilder
from analysis.scorer import Scorer
from core.aligner import Aligner
from core.audio_capture import AudioCapture
from core.diarization import Diarizer
from core.transcription import Transcriber
from core.vad import VoiceActivityDetector
from models.schemas import Scorecard, Session, Settings, Utterance
from utils.logger import get_logger

logger = get_logger(__name__)


class Orchestrator:
    """Central coordinator that wires together the full analysis pipeline.

    Args:
        settings: Application settings instance.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._audio_capture = AudioCapture(settings)
        self._vad = VoiceActivityDetector(settings)
        self._diarizer = Diarizer(settings)
        self._transcriber = Transcriber(settings)
        self._aligner = Aligner()
        self._llm_client = LLMClient(settings)
        self._prompt_builder = PromptBuilder()
        self._scorer = Scorer()

    def initialize(self) -> None:
        """Load all models and open audio streams.

        Raises:
            NotImplementedError: Scaffold only — implementation pending.
        """
        raise NotImplementedError("Orchestrator.initialize is not yet implemented")

    def run_session(self) -> Session:
        """Execute a full capture → analyse → score session.

        Returns:
            A completed ``Session`` with speakers, utterances, and scorecards.

        Raises:
            NotImplementedError: Scaffold only — implementation pending.
        """
        raise NotImplementedError("Orchestrator.run_session is not yet implemented")

    def analyze_utterances(self, utterances: list[Utterance]) -> list[Scorecard]:
        """Send a batch of utterances through the LLM analysis pipeline.

        Args:
            utterances: Speaker-attributed transcript segments.

        Returns:
            List of ``Scorecard`` evaluations.

        Raises:
            NotImplementedError: Scaffold only — implementation pending.
        """
        raise NotImplementedError("Orchestrator.analyze_utterances is not yet implemented")

    def shutdown(self) -> None:
        """Release all resources and close streams.

        Raises:
            NotImplementedError: Scaffold only — implementation pending.
        """
        raise NotImplementedError("Orchestrator.shutdown is not yet implemented")
