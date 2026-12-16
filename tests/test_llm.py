"""Provider selection and provider-specific response handling (no network)."""

from types import SimpleNamespace

import pytest

from app.config import Settings
from app.llm import (
    ClaudeLLM,
    GeminiLLM,
    LLMError,
    LLMResult,
    MistralLLM,
    _gemini_error_message,
    _mistral_error_message,
    _mistral_text,
    build_llm,
)


def test_default_provider_is_gemini():
    assert isinstance(build_llm(Settings(_env_file=None)), GeminiLLM)


@pytest.mark.parametrize("provider, cls", [("mistral", MistralLLM), ("claude", ClaudeLLM)])
def test_other_providers_can_be_selected(provider, cls):
    assert isinstance(build_llm(Settings(llm_provider=provider, _env_file=None)), cls)


@pytest.mark.parametrize(
    "llm", [GeminiLLM("", "m", 10, "low"), MistralLLM("", "m", 10), ClaudeLLM("", "m", "low", 10)]
)
def test_missing_key_gives_clear_error(llm):
    with pytest.raises(LLMError, match="API_KEY is not set"):
        list(llm.stream_answer("sys", [{"role": "user", "content": "hi"}], LLMResult()))


def test_mistral_text_handles_strings_and_typed_chunks():
    assert _mistral_text("hello") == "hello"
    assert _mistral_text(None) == ""
    chunks = [SimpleNamespace(type="thinking", text="hmm"), SimpleNamespace(type="text", text="answer")]
    assert _mistral_text(chunks) == "answer"  # reasoning text is never shown to the user


def test_mistral_error_messages():
    assert "billing" in _mistral_error_message(402)
    assert "rejected" in _mistral_error_message(401)
    assert "(503)" in _mistral_error_message(503)


def test_gemini_error_messages():
    assert "overloaded" in _gemini_error_message(503)
    assert "quota" in _gemini_error_message(429)
    assert "GEMINI_MODEL" in _gemini_error_message(404)


def test_gemini_safety_stops_count_as_refusals():
    assert GeminiLLM._STOP_REASONS["SAFETY"] == "refusal"
    assert GeminiLLM._STOP_REASONS["MAX_TOKENS"] == "max_tokens"


# ---- Gemini retry / fallback when the API is overloaded -------------------------

from google.genai import errors as genai_errors  # noqa: E402


def _chunk(text, model):
    return SimpleNamespace(prompt_feedback=None, usage_metadata=None, model_version=model, text=text, candidates=[])


class _FakeModels:
    """Fails with the given status codes in order, then streams 'ok' from whichever model is asked."""

    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = []

    def generate_content_stream(self, model, contents, config):
        self.calls.append(model)
        if self.failures:
            code = self.failures.pop(0)
            raise genai_errors.APIError(code, {"error": {"message": "overloaded", "status": "UNAVAILABLE"}})
        yield _chunk("ok", model)


def _gemini_with(failures, fallbacks=("backup-model",)):
    llm = GeminiLLM("key", "main-model", 100, "low", fallback_models=fallbacks, retry_delay=0)
    llm._client = SimpleNamespace(models=_FakeModels(failures))
    return llm


def test_gemini_retries_once_when_overloaded():
    llm, result = _gemini_with([503]), LLMResult()
    assert "".join(llm.stream_answer("sys", [{"role": "user", "content": "q"}], result)) == "ok"
    assert llm._client.models.calls == ["main-model", "main-model"]
    assert result.model == "main-model"


def test_gemini_falls_back_to_second_model():
    llm, result = _gemini_with([503, 503]), LLMResult()
    assert "".join(llm.stream_answer("sys", [{"role": "user", "content": "q"}], result)) == "ok"
    assert llm._client.models.calls == ["main-model", "main-model", "backup-model"]
    assert result.model == "backup-model"


def test_gemini_gives_up_with_clear_error():
    llm = _gemini_with([503, 503, 503, 503])
    with pytest.raises(LLMError, match="overloaded"):
        list(llm.stream_answer("sys", [{"role": "user", "content": "q"}], LLMResult()))


def test_gemini_does_not_retry_non_transient_errors():
    llm = _gemini_with([400])
    with pytest.raises(LLMError, match="rejected"):
        list(llm.stream_answer("sys", [{"role": "user", "content": "q"}], LLMResult()))
    assert llm._client.models.calls == ["main-model"]
