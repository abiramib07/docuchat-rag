"""LLM clients.

`LLM` is the interface the RAG pipeline depends on: stream text for a prompt and
report usage/stop reason into an `LLMResult`. Three implementations:
  - `GeminiLLM` (default): Google Gemini API, Gemini Flash-Lite
  - `MistralLLM`: Mistral API, e.g. open-weight Mistral Small
  - `ClaudeLLM`: Anthropic API
Tests use a fake. `build_llm` picks one from settings.

Stop reasons are normalised to one vocabulary so the pipeline doesn't care which
provider answered: "end_turn", "max_tokens", "refusal", or the provider's raw value.
"""

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import anthropic
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from mistralai.client import Mistral
from mistralai.client import errors as mistral_errors

if TYPE_CHECKING:
    from app.config import Settings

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


class MistralLLM:
    _STOP_REASONS = {"stop": "end_turn", "length": "max_tokens", "model_length": "max_tokens"}

    def __init__(self, api_key: str, model: str, max_tokens: int):
        self._client = Mistral(api_key=api_key, timeout_ms=60_000) if api_key else None
        self._model = model
        self._max_tokens = max_tokens

    def stream_answer(self, system: str, messages: list[dict], result: LLMResult) -> Iterator[str]:
        if self._client is None:
            raise LLMError("MISTRAL_API_KEY is not set. Add it to .env and restart.")
        try:
            stream = self._client.chat.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                # Low temperature: we want faithful extraction from sources, not creativity.
                temperature=0.2,
                messages=[{"role": "system", "content": system}, *messages],
            )
            with stream as events:
                for event in events:
                    chunk = event.data
                    if chunk.usage:
                        result.input_tokens = chunk.usage.prompt_tokens or 0
                        result.output_tokens = chunk.usage.completion_tokens or 0
                    result.model = chunk.model
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if text := _mistral_text(choice.delta.content):
                        yield text
                    if choice.finish_reason:
                        reason = str(choice.finish_reason)
                        result.stop_reason = self._STOP_REASONS.get(reason, reason)
        except mistral_errors.MistralError as exc:
            raise LLMError(_mistral_error_message(exc.status_code)) from exc
        except mistral_errors.NoResponseError as exc:
            raise LLMError("Could not reach the Mistral API.") from exc


def _mistral_text(content) -> str:
    """Delta content is usually a string, but can be a list of typed chunks
    (e.g. reasoning models emit 'thinking' chunks). Keep only the answer text."""
    if not content or not isinstance(content, (str, list)):
        return ""
    if isinstance(content, str):
        return content
    return "".join(getattr(part, "text", "") for part in content if getattr(part, "type", "") == "text")


def _mistral_error_message(status: int) -> str:
    return {
        401: "The Mistral API key was rejected.",
        402: "Mistral billing isn't set up for this key (activate a plan in the Mistral console).",
        429: "The model is rate limited right now; please retry shortly.",
    }.get(status, f"The model API returned an error ({status}).")


class GeminiLLM:
    _STOP_REASONS = {
        "STOP": "end_turn",
        "MAX_TOKENS": "max_tokens",
        # Gemini's safety/policy stops map to our "refusal" so the pipeline handles them uniformly
        "SAFETY": "refusal", "PROHIBITED_CONTENT": "refusal", "BLOCKLIST": "refusal",
        "SPII": "refusal", "RECITATION": "refusal",
    }

    # Transient errors worth retrying: rate limited, server error, overloaded
    _RETRYABLE = {429, 500, 503}

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int,
        thinking_level: str,
        fallback_models: tuple[str, ...] = (),
        retry_delay: float = 1.5,
    ):
        self._client = (
            genai.Client(api_key=api_key, http_options=genai_types.HttpOptions(timeout=60_000)) if api_key else None
        )
        self._model = model
        self._fallbacks = tuple(m for m in fallback_models if m and m != model)
        self._retry_delay = retry_delay
        self._config = genai_types.GenerateContentConfig(
            max_output_tokens=max_tokens,
            # Low temperature: we want faithful extraction from sources, not creativity.
            temperature=0.2,
            # Grounded Q&A doesn't need long hidden reasoning; it adds seconds of latency.
            thinking_config=genai_types.ThinkingConfig(thinking_level=thinking_level),
        )

    def stream_answer(self, system: str, messages: list[dict], result: LLMResult) -> Iterator[str]:
        if self._client is None:
            raise LLMError("GEMINI_API_KEY is not set. Add it to .env and restart.")
        contents = [
            # Gemini calls the assistant role "model"
            genai_types.Content(
                role="model" if m["role"] == "assistant" else "user", parts=[genai_types.Part(text=m["content"])]
            )
            for m in messages
        ]
        config = self._config.model_copy(update={"system_instruction": system})

        # The free tier regularly returns 503 "overloaded". Before any text has been sent to the
        # user, that's safe to hide: retry once after a short pause, then try the fallback model(s).
        # Once text has streamed we can't switch models mid-answer, so the error is surfaced.
        attempts = [(m, try_no) for m in (self._model, *self._fallbacks) for try_no in (1, 2)]
        last_error: genai_errors.APIError | None = None
        for i, (model, try_no) in enumerate(attempts):
            started = False
            try:
                for chunk in self._client.models.generate_content_stream(model=model, contents=contents, config=config):
                    if chunk.prompt_feedback and chunk.prompt_feedback.block_reason:
                        result.stop_reason = "refusal"
                        return
                    if chunk.usage_metadata:
                        result.input_tokens = chunk.usage_metadata.prompt_token_count or 0
                        result.output_tokens = chunk.usage_metadata.candidates_token_count or 0
                    result.model = chunk.model_version or model
                    if chunk.text:
                        started = True
                        yield chunk.text
                    if chunk.candidates and chunk.candidates[0].finish_reason:
                        reason = chunk.candidates[0].finish_reason.name
                        result.stop_reason = self._STOP_REASONS.get(reason, reason)
                return
            except genai_errors.APIError as exc:
                last_error = exc
                if started or exc.code not in self._RETRYABLE or i == len(attempts) - 1:
                    raise LLMError(_gemini_error_message(exc.code)) from exc
                logger.warning(
                    "gemini call failed, retrying",
                    extra={"fields": {"model": model, "attempt": try_no, "status": exc.code,
                                      "next_model": attempts[i + 1][0]}},
                )
                time.sleep(self._retry_delay * try_no)
        if last_error is not None:  # pragma: no cover - loop always returns or raises
            raise LLMError(_gemini_error_message(last_error.code)) from last_error


def _gemini_error_message(status: int) -> str:
    return {
        400: "The Gemini API rejected the request (check that GEMINI_API_KEY is valid).",
        403: "The Gemini API key doesn't have access to this model.",
        404: "This Gemini model isn't available to your key; set GEMINI_MODEL in .env.",
        429: "Gemini rate limit or free-tier quota reached; please retry shortly.",
        503: "The Gemini model is overloaded right now; please retry shortly.",
    }.get(status, f"The model API returned an error ({status}).")


def build_llm(settings: "Settings") -> LLM:
    if settings.llm_provider == "gemini":
        return GeminiLLM(
            settings.gemini_api_key,
            settings.gemini_model,
            settings.llm_max_tokens,
            settings.gemini_thinking_level,
            fallback_models=tuple(m.strip() for m in settings.gemini_fallback_models.split(",")),
        )
    if settings.llm_provider == "claude":
        return ClaudeLLM(
            settings.anthropic_api_key, settings.claude_model, settings.claude_effort, settings.llm_max_tokens
        )
    return MistralLLM(settings.mistral_api_key, settings.mistral_model, settings.llm_max_tokens)
