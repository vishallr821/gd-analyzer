"""LLM API client supporting OpenAI and Grok (via OpenAI SDK with custom base_url)."""

from __future__ import annotations

import time
from typing import Any

from models.schemas import LLMProvider, Settings
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Retry configuration ─────────────────────────────────────────────────────
_MAX_RETRIES = 5
_BASE_BACKOFF_S = 1.0  # Exponential backoff base: 1s, 2s, 4s
_DEFAULT_TEMPERATURE = 0.3
_DEFAULT_MAX_TOKENS = 1500

# ── Provider base URLs ──────────────────────────────────────────────────────
_PROVIDER_BASE_URLS: dict[LLMProvider, str | None] = {
    LLMProvider.OPENAI: None,  # Uses default OpenAI endpoint
    LLMProvider.GROK: "https://api.groq.com/openai/v1", # Changed to Groq's endpoint
}

_PROVIDER_DEFAULT_MODELS: dict[LLMProvider, str] = {
    LLMProvider.OPENAI: "gpt-4o-mini",
    LLMProvider.GROK: "llama-3.3-70b-versatile", # Groq's best-performing free model
}


class LLMClient:
    """Unified client for LLM chat completions via OpenAI-compatible APIs.

    Supports OpenAI and Grok (which uses the OpenAI SDK with a custom
    ``base_url``).  Includes retry logic with exponential backoff for
    rate-limit errors and logs token usage per call.

    Args:
        settings: Application settings providing ``LLM_PROVIDER``,
            ``LLM_API_KEY``, and optionally a model override.
        model: Override the default model name for the provider.
    """

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self._provider: LLMProvider = settings.LLM_PROVIDER
        self._api_key: str = settings.LLM_API_KEY
        self._model: str = model or _PROVIDER_DEFAULT_MODELS.get(
            self._provider, "gpt-4o-mini"
        )
        self._client: Any = None

    def initialize(self) -> None:
        """Set up the underlying OpenAI client for the configured provider.

        Must be called before :meth:`complete`.
        """
        base_url = _PROVIDER_BASE_URLS.get(self._provider)

        logger.info(
            "Initializing LLM client — provider=%s, model=%s, base_url=%s",
            self._provider.value,
            self._model,
            base_url or "default",
        )

        import openai  # Lazy import — heavy SDK dependency

        self._client = openai.OpenAI(
            api_key=self._api_key,
            base_url=base_url,
        )

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = _DEFAULT_TEMPERATURE,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
    ) -> str:
        """Send a chat completion request with retry logic.

        Args:
            system: System-level instruction for the LLM.
            user: User-level message content.
            temperature: Sampling temperature (default 0.3 for consistency).
            max_tokens: Maximum tokens in the response (default 1500).

        Returns:
            The LLM's response text.

        Raises:
            RuntimeError: If :meth:`initialize` has not been called.
            openai.APIError: If all retry attempts are exhausted.
        """
        if self._client is None:
            raise RuntimeError("LLM client not initialized — call initialize() first")

        import openai  # Lazy import for exception classes

        last_error: Exception | None = None

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                # Log token usage
                usage = response.usage
                if usage is not None:
                    logger.info(
                        "LLM response — model=%s, prompt_tokens=%d, "
                        "completion_tokens=%d, total_tokens=%d",
                        self._model,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        usage.total_tokens,
                    )

                content = response.choices[0].message.content or ""
                return content.strip()

            except openai.RateLimitError as exc:
                last_error = exc
                backoff = _BASE_BACKOFF_S * (2 ** (attempt - 1))
                logger.warning(
                    "Rate-limited (attempt %d/%d) — retrying in %.1fs",
                    attempt,
                    _MAX_RETRIES,
                    backoff,
                )
                time.sleep(backoff)

            except openai.APIError as exc:
                last_error = exc
                logger.error("LLM API error on attempt %d/%d: %s", attempt, _MAX_RETRIES, exc)
                if attempt == _MAX_RETRIES:
                    break
                backoff = _BASE_BACKOFF_S * (2 ** (attempt - 1))
                time.sleep(backoff)

        raise last_error  # type: ignore[misc]
