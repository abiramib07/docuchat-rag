"""LLM client.

`LLM` is the interface the RAG pipeline depends on: stream text for a prompt and
report usage/stop reason into an `LLMResult`. `ClaudeLLM` is the real
implementation; tests use a fake.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import anthropic

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model could not produce an answer (API failure, refusal, misconfiguration)."""


@dataclass
class LLMResult:
    """Filled in by the LLM as the stream finishes."""

    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None
    model: str | None = None


class LLM(Protocol):
    def stream_answer(self, system: str, messages: list[dict], result: LLMResult) -> Iterator[str]: ...


class ClaudeLLM:
    def __init__(self, api_key: str, model: str, effort: str, max_tokens: int):
        if not api_key:
            # Fail on first use with a clear message rather than at startup,
            # so uploading/indexing still works without a key.
            self._client = None
        else:
            self._client = anthropic.Anthropic(api_key=api_key, timeout=60.0, max_retries=2)
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens

    def stream_answer(self, system: str, messages: list[dict], result: LLMResult) -> Iterator[str]:
        if self._client is None:
            raise LLMError("ANTHROPIC_API_KEY is not set. Add it to .env and restart.")
        try:
            with self._client.beta.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=messages,
                # Grounded Q&A over ~3k tokens doesn't need deep reasoning; low effort = faster + cheaper.
                output_config={"effort": self._effort},
                # If a safety classifier declines, the API retries on its default fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise LLMError("The Anthropic API key was rejected.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("The model is rate limited right now; please retry shortly.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"The model API returned an error ({exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the model API.") from exc

        result.input_tokens = final.usage.input_tokens
        result.output_tokens = final.usage.output_tokens
        result.stop_reason = final.stop_reason
        result.model = final.model
