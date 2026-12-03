
import pytest

from reasontree.models import SearchNode
from reasontree.providers.anthropic import AnthropicProvider
from reasontree.providers.base import ProviderRequestError
from reasontree.providers.gemini import GeminiInteractionsProvider
from reasontree.providers.ollama import OllamaProvider
from reasontree.providers.openai_compatible import OpenAICompatibleProvider
from reasontree.providers.transformers import TransformersProvider
from reasontree.tasks.base import ReasoningTask

VALID_TEXT = '{"candidates":[{"state":{"answer":42},"action":"answer","summary":"found","score":0.9,"is_solution":true}]}'


def test_openai_compatible_adapter_builds_chat_completions_request(monkeypatch):
    seen = {}

    def fake_request(url, **kwargs):
        seen["url"] = url
        seen["headers"] = kwargs["headers"]
        seen["payload"] = kwargs["payload"]
        seen["timeout"] = kwargs["timeout_seconds"]
        return {"choices": [{"message": {"content": VALID_TEXT}, "finish_reason": "stop"}], "usage": {"completion_tokens": 17}}

    monkeypatch.setattr("reasontree.providers.openai_compatible.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    provider = OpenAICompatibleProvider("http://127.0.0.1:1234/v1", "local-model", api_key="secret")
    result = provider.propose(task, node, limit=2, temperature=0, seed=3)
    assert seen["url"] == "http://127.0.0.1:1234/v1/chat/completions"
    assert seen["payload"]["model"] == "local-model"
    assert seen["payload"]["seed"] == 3
    assert seen["payload"]["response_format"]["type"] == "json_schema"
    assert seen["headers"]["Authorization"] == "Bearer secret"
    assert "successor states" in seen["payload"]["messages"][0]["content"]
    assert result.output_tokens == 17
    assert result.candidates[0].state["answer"] == 42


def test_openai_auto_structured_output_downgrades_only_on_format_rejection(monkeypatch):
    calls = []

    def fake_request(url, **kwargs):
        calls.append(kwargs["payload"])
        if len(calls) == 1:
            raise ProviderRequestError("bad response format", provider="test", status_code=400, response_excerpt="json_schema is not supported")
        return {"choices": [{"message": {"content": VALID_TEXT}}]}

    monkeypatch.setattr("reasontree.providers.openai_compatible.request_json", fake_request)
    task = ReasoningTask.from_question("Answer 42")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    provider = OpenAICompatibleProvider("http://127.0.0.1:1234/v1", "local")
    provider.propose(task, node, limit=1, temperature=0, seed=1)
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"] == {"type": "json_object"}


def test_ollama_adapter_uses_native_chat_endpoint(monkeypatch):
    seen = {}

    def fake_request(url, **kwargs):
        seen["url"] = url
        seen["payload"] = kwargs["payload"]
        return {"message": {"content": VALID_TEXT}, "eval_count": 9}

    monkeypatch.setattr("reasontree.providers.ollama.request_json", fake_request)
    task = ReasoningTask.from_question("Do the task.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    result = OllamaProvider(model_name="tiny-local").propose(task, node, limit=1, temperature=0, seed=4)
    assert seen["url"] == "http://127.0.0.1:11434/api/chat"
    assert isinstance(seen["payload"]["format"], dict)
    assert result.output_tokens == 9


def test_transformers_provider_is_lazy_and_does_not_download_on_construction():
    provider = TransformersProvider(model_name="/models/not-loaded-yet")
    assert provider.name == "transformers-local"
    assert provider._model is None


def test_openai_compatible_direct_answer_uses_separate_prompt(monkeypatch):
    seen = {}

    def fake_request(url, **kwargs):
        seen["payload"] = kwargs["payload"]
        return {"choices": [{"message": {"content": VALID_TEXT}}]}

    monkeypatch.setattr("reasontree.providers.openai_compatible.request_json", fake_request)
    task = ReasoningTask.from_question("What is the answer?")
    provider = OpenAICompatibleProvider("http://127.0.0.1:1234/v1", "local-model")
    result = provider.answer(task, temperature=0, seed=1)
    assert result.candidates[0].state["answer"] == 42
    assert "single direct-answer pass" in seen["payload"]["messages"][0]["content"]


def test_anthropic_messages_adapter_uses_native_system_and_schema(monkeypatch):
    seen = {}

    def fake_request(url, **kwargs):
        seen["url"] = url
        seen["headers"] = kwargs["headers"]
        seen["payload"] = kwargs["payload"]
        return {"content": [{"type": "text", "text": VALID_TEXT}], "usage": {"output_tokens": 21}, "stop_reason": "end_turn"}

    monkeypatch.setattr("reasontree.providers.anthropic.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    result = AnthropicProvider("claude-test", "fake-key").propose(task, node, limit=2, temperature=0.2, seed=2)
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == "fake-key"
    assert seen["payload"]["output_config"]["format"]["type"] == "json_schema"
    assert "successor states" in seen["payload"]["messages"][0]["content"]
    assert result.output_tokens == 21


def test_gemini_interactions_uses_current_steps_response(monkeypatch):
    seen = {}

    def fake_request(url, **kwargs):
        seen["url"] = url
        seen["headers"] = kwargs["headers"]
        seen["payload"] = kwargs["payload"]
        return {"id": "int_123", "steps": [{"type": "model_output", "content": [{"type": "text", "text": VALID_TEXT}]}], "usage": {"output_tokens": 13}}

    monkeypatch.setattr("reasontree.providers.gemini.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    result = GeminiInteractionsProvider("gemini-test", "fake-key").propose(task, node, limit=1, temperature=0, seed=9)
    assert seen["url"].endswith("/interactions")
    assert seen["headers"]["x-goog-api-key"] == "fake-key"
    assert seen["payload"]["response_format"]["mime_type"] == "application/json"
    assert result.output_tokens == 13


def test_gemini_auto_downgrades_schema_then_json(monkeypatch):
    calls = []

    def fake_request(url, **kwargs):
        calls.append(kwargs["payload"].copy())
        if len(calls) == 1:
            raise ProviderRequestError("format rejected", provider="gemini", status_code=400, response_excerpt="response_format schema not supported")
        return {"steps": [{"type": "model_output", "content": [{"type": "text", "text": VALID_TEXT}]}]}

    monkeypatch.setattr("reasontree.providers.gemini.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    GeminiInteractionsProvider("gemini-test", "fake-key").propose(task, node, limit=1, temperature=0, seed=9)
    assert "schema" in calls[0]["response_format"]
    assert calls[1]["response_format"] == {"type": "text", "mime_type": "application/json"}


def test_provider_rejects_api_key_over_remote_http():
    with pytest.raises(ValueError, match="HTTPS"):
        OpenAICompatibleProvider("http://model.example/v1", "model", api_key="not-a-real-secret")



def test_openai_compatible_rejects_query_or_fragment_in_base_url():
    with pytest.raises(ValueError, match="query string or fragment"):
        OpenAICompatibleProvider("https://api.example.com/v1?token=unsafe", "model")
    with pytest.raises(ValueError, match="query string or fragment"):
        OpenAICompatibleProvider("https://api.example.com/v1#fragment", "model")

def test_custom_provider_module_only_requires_search_contract(monkeypatch):
    import sys

    from reasontree.providers.module import provider_from_module

    class SearchOnlyProvider:
        name = "search-only"
        model_name = "local"

        def propose(self, task, node, *, limit, temperature, seed):
            return None

    class FakeModule:
        create_provider = SearchOnlyProvider

    monkeypatch.setitem(sys.modules, "test_search_only_provider", FakeModule())
    monkeypatch.setenv("REASONTREE_PROVIDER_MODULE", "test_search_only_provider:create_provider")
    assert provider_from_module().name == "search-only"


def test_openai_responses_adapter_uses_native_responses_schema(monkeypatch):
    from reasontree.providers.openai_responses import OpenAIResponsesProvider

    seen = {}

    def fake_request(url, **kwargs):
        seen["url"] = url
        seen["payload"] = kwargs["payload"]
        seen["headers"] = kwargs["headers"]
        return {
            "id": "resp_fixture",
            "status": "completed",
            "output_text": VALID_TEXT,
            "usage": {"output_tokens": 14},
        }

    monkeypatch.setattr("reasontree.providers.openai_responses.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    provider = OpenAIResponsesProvider(model_name="fixture-model", api_key="fixture-key")
    result = provider.propose(task, node, limit=1, temperature=0.1, seed=17)
    assert seen["url"] == "https://api.openai.com/v1/responses"
    assert seen["headers"]["Authorization"] == "Bearer fixture-key"
    assert seen["payload"]["text"]["format"]["type"] == "json_schema"
    assert seen["payload"]["max_output_tokens"] == 1400
    assert result.output_tokens == 14
    assert result.raw_metadata["seed_forwarded"] is False


def test_openai_responses_auto_downgrades_schema_to_json_object(monkeypatch):
    from reasontree.providers.openai_responses import OpenAIResponsesProvider

    calls = []

    def fake_request(url, **kwargs):
        calls.append(kwargs["payload"])
        if len(calls) == 1:
            raise ProviderRequestError("unsupported text.format json_schema", provider="openai-responses", status_code=400, response_excerpt="text.format json_schema is not supported")
        return {"output_text": VALID_TEXT}

    monkeypatch.setattr("reasontree.providers.openai_responses.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    OpenAIResponsesProvider(model_name="fixture-model").propose(task, node, limit=1, temperature=0, seed=1)
    assert calls[0]["text"]["format"]["type"] == "json_schema"
    assert calls[1]["text"]["format"] == {"type": "json_object"}


def test_openai_responses_retries_without_unsupported_temperature(monkeypatch):
    from reasontree.providers.openai_responses import OpenAIResponsesProvider

    calls = []

    def fake_request(url, **kwargs):
        calls.append(kwargs["payload"].copy())
        if len(calls) == 1:
            raise ProviderRequestError("temperature not supported for this model", provider="openai-responses", status_code=400, response_excerpt="temperature is not supported for this model")
        return {"output_text": VALID_TEXT}

    monkeypatch.setattr("reasontree.providers.openai_responses.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    result = OpenAIResponsesProvider(model_name="reasoning-model").propose(task, node, limit=1, temperature=0.2, seed=1)
    assert calls[0]["temperature"] == 0.2
    assert "temperature" not in calls[1]
    assert result.raw_metadata["temperature_forwarded"] is False


def test_gemini_generation_parameters_are_model_aware(monkeypatch):
    from reasontree.providers.gemini import GeminiGenerateContentProvider

    calls = []

    def fake_request(url, **kwargs):
        calls.append((url, kwargs["headers"], kwargs["payload"]))
        return {"candidates": [{"content": {"parts": [{"text": VALID_TEXT}]}}]}

    monkeypatch.setattr("reasontree.providers.gemini.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    GeminiGenerateContentProvider("gemini-3.8-flash", "fake-key").propose(task, node, limit=1, temperature=0.4, seed=9)
    GeminiGenerateContentProvider("gemini-2.5-flash", "fake-key").propose(task, node, limit=1, temperature=0.4, seed=9)
    assert "temperature" not in calls[0][2]["generationConfig"]
    assert calls[1][2]["generationConfig"]["temperature"] == 0.4
    assert calls[0][2]["generationConfig"]["seed"] == 9
    assert calls[0][0].endswith(":generateContent")
    assert "key=" not in calls[0][0]
    assert calls[0][1]["x-goog-api-key"] == "fake-key"


def test_anthropic_and_gemini_reject_remote_plain_http_when_keyed():
    from reasontree.providers.anthropic import AnthropicProvider
    from reasontree.providers.gemini import GeminiGenerateContentProvider

    with pytest.raises(ValueError, match="HTTPS"):
        AnthropicProvider("model", "key", base_url="http://api.example.com")
    with pytest.raises(ValueError, match="HTTPS"):
        GeminiGenerateContentProvider("model", "key", base_url="http://api.example.com")


def test_anthropic_auto_downgrades_schema_only_after_format_rejection(monkeypatch):
    calls = []

    def fake_request(url, **kwargs):
        calls.append(kwargs["payload"].copy())
        if len(calls) == 1:
            raise ProviderRequestError(
                "unsupported schema", provider="anthropic", status_code=400,
                response_excerpt="output_config format json_schema is not supported",
            )
        return {"content": [{"type": "text", "text": VALID_TEXT}]}

    monkeypatch.setattr("reasontree.providers.anthropic.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    result = AnthropicProvider("claude-test", "fake-key").propose(
        task, node, limit=1, temperature=0.25, seed=9
    )
    assert "output_config" in calls[0]
    assert "output_config" not in calls[1]
    assert calls[0]["temperature"] == 0.25
    assert result.raw_metadata["seed_forwarded"] is False


def test_gemini_generate_content_rejects_unknown_structured_mode():
    from reasontree.providers.gemini import GeminiGenerateContentProvider

    with pytest.raises(ValueError, match="structured_output"):
        GeminiGenerateContentProvider("gemini-test", "fake-key", structured_output="xml")


def test_public_provider_package_exports_openai_responses_adapter():
    from reasontree.providers import OpenAIResponsesProvider

    assert OpenAIResponsesProvider.__name__ == "OpenAIResponsesProvider"


def test_transformers_lazy_load_is_serialized_across_threads(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    provider = TransformersProvider("/models/fixture")
    count = 0
    guard = threading.Lock()

    def load_once(self):
        nonlocal count
        time.sleep(0.01)
        with guard:
            count += 1
            self._model = object()

    monkeypatch.setattr(TransformersProvider, "_load_unlocked", load_once)
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _: provider._load(), range(8)))
    assert count == 1


def test_request_json_preserves_retry_after_seconds(monkeypatch):
    import io
    import urllib.error

    from reasontree.providers.http import request_json

    def raise_rate_limit(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 429, "rate limited", {"Retry-After": "2.5"}, io.BytesIO(b"slow down")
        )

    monkeypatch.setattr("urllib.request.urlopen", raise_rate_limit)
    with pytest.raises(ProviderRequestError) as captured:
        request_json("https://api.example.test/v1", provider="fixture")
    assert captured.value.retryable is True
    assert captured.value.retry_after_seconds == 2.5


def test_request_json_handles_http_date_retry_after(monkeypatch):
    import io
    import urllib.error
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    from reasontree.providers.http import request_json

    target = datetime.now(timezone.utc) + timedelta(seconds=5)
    retry_after = format_datetime(target, usegmt=True)

    def raise_rate_limit(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 429, "rate limited", {"Retry-After": retry_after}, io.BytesIO(b"slow down")
        )

    monkeypatch.setattr("urllib.request.urlopen", raise_rate_limit)
    with pytest.raises(ProviderRequestError) as captured:
        request_json("https://api.example.test/v1", provider="fixture")
    assert 0 <= captured.value.retry_after_seconds <= 5


def test_anthropic_retries_once_without_unsupported_temperature(monkeypatch):
    calls = []

    def fake_request(url, **kwargs):
        calls.append(kwargs["payload"].copy())
        if "temperature" in kwargs["payload"]:
            raise ProviderRequestError(
                "temperature unsupported", provider="anthropic", status_code=400,
                response_excerpt="temperature is not supported for this model",
            )
        return {"content": [{"type": "text", "text": VALID_TEXT}], "usage": {"output_tokens": 8}}

    monkeypatch.setattr("reasontree.providers.anthropic.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    result = AnthropicProvider("claude-latest", "fake-key").propose(
        task, node, limit=1, temperature=0, seed=1
    )
    assert "temperature" in calls[0]
    assert "temperature" not in calls[1]
    assert result.raw_metadata["temperature_forwarded"] is False


def test_openai_compatible_retries_unsupported_sampling_and_token_parameters(monkeypatch):
    calls = []

    def fake_request(url, **kwargs):
        payload = kwargs["payload"].copy()
        calls.append(payload)
        if "temperature" in payload:
            raise ProviderRequestError("temperature is not supported", provider="fixture", status_code=400, response_excerpt="temperature is not supported")
        if "seed" in payload:
            raise ProviderRequestError("seed is not supported", provider="fixture", status_code=400, response_excerpt="seed is not supported")
        if "max_tokens" in payload:
            raise ProviderRequestError("max_tokens is not supported", provider="fixture", status_code=400, response_excerpt="max_tokens is not supported")
        return {"choices": [{"message": {"content": VALID_TEXT}, "finish_reason": "stop"}]}

    monkeypatch.setattr("reasontree.providers.openai_compatible.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    result = OpenAICompatibleProvider("http://127.0.0.1:1234/v1", "fixture-model").propose(
        task, node, limit=1, temperature=0, seed=4
    )
    assert len(calls) == 4
    assert "temperature" not in calls[-1]
    assert "seed" not in calls[-1]
    assert calls[-1]["max_completion_tokens"] == 1400
    assert result.raw_metadata["omitted_parameters"] == ["temperature", "seed", "max_tokens->max_completion_tokens"]


def test_openai_compatible_does_not_retry_model_errors_as_parameter_errors(monkeypatch):
    calls = []

    def fake_request(url, **kwargs):
        calls.append(kwargs["payload"])
        raise ProviderRequestError(
            "invalid model id", provider="fixture", status_code=400,
            response_excerpt="model does not exist",
        )

    monkeypatch.setattr("reasontree.providers.openai_compatible.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    with pytest.raises(ProviderRequestError, match="invalid model id"):
        OpenAICompatibleProvider("http://127.0.0.1:1234/v1", "missing-model").propose(
            task, node, limit=1, temperature=0, seed=4
        )
    assert len(calls) == 1


def test_openai_compatible_carries_parameter_downgrades_across_format_fallback(monkeypatch):
    calls = []

    def fake_request(url, **kwargs):
        payload = kwargs["payload"].copy()
        calls.append(payload)
        if "temperature" in payload:
            raise ProviderRequestError("temperature unsupported", provider="fixture", status_code=400, response_excerpt="temperature is not supported")
        if "seed" in payload:
            raise ProviderRequestError("seed unsupported", provider="fixture", status_code=400, response_excerpt="seed is not supported")
        if "max_tokens" in payload:
            raise ProviderRequestError("max_tokens unsupported", provider="fixture", status_code=400, response_excerpt="max_tokens is not supported")
        if payload.get("response_format", {}).get("type") == "json_schema":
            raise ProviderRequestError("schema unsupported", provider="fixture", status_code=400, response_excerpt="json_schema is not supported")
        return {"choices": [{"message": {"content": VALID_TEXT}, "finish_reason": "stop"}]}

    monkeypatch.setattr("reasontree.providers.openai_compatible.request_json", fake_request)
    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    result = OpenAICompatibleProvider("http://127.0.0.1:1234/v1", "fixture-model").propose(
        task, node, limit=1, temperature=0, seed=4
    )
    assert len(calls) == 5
    assert calls[-1]["response_format"] == {"type": "json_object"}
    assert "temperature" not in calls[-1] and "seed" not in calls[-1]
    assert calls[-1]["max_completion_tokens"] == 1400
    assert result.raw_metadata["omitted_parameters"] == ["temperature", "seed", "max_tokens->max_completion_tokens"]
