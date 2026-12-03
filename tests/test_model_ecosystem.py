import json

import pytest

from reasontree.models import Candidate, ProviderResponse, SearchNode
from reasontree.providers.base import ProviderRequestError
from reasontree.providers.capabilities import inspect_hardware, inspect_provider
from reasontree.providers.environment import load_env_file
from reasontree.providers.factory import provider_from_env
from reasontree.providers.fallback import FailoverProvider
from reasontree.providers.ollama import OllamaProvider
from reasontree.providers.transformers import TransformersProvider
from reasontree.tasks.base import ReasoningTask


def test_env_loader_quotes_comments_and_existing_process_env_wins(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('A="quoted value"\nB=value # comment\nC=from-file\n', encoding="utf-8")
    monkeypatch.setenv("C", "from-process")
    load_env_file(env_file)
    import os
    assert os.environ["A"] == "quoted value"
    assert os.environ["B"] == "value"
    assert os.environ["C"] == "from-process"


def test_provider_factory_supports_native_provider_and_vendor_key(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("REASONTREE_PROVIDER=anthropic\nREASONTREE_MODEL=claude-example\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for name in ("REASONTREE_PROVIDER", "REASONTREE_MODEL", "REASONTREE_BASE_URL", "REASONTREE_API_KEY", "REASONTREE_FALLBACKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    provider = provider_from_env()
    assert provider.name == "anthropic"
    assert provider.model_name == "claude-example"
    assert provider.api_key == "dummy"


def test_provider_factory_fallback_chain_is_explicit_and_secret_free(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'REASONTREE_PROVIDER=ollama\nREASONTREE_FALLBACKS=[{"provider":"ollama","model":"backup:small"}]\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for name in ("REASONTREE_PROVIDER", "REASONTREE_MODEL", "REASONTREE_BASE_URL", "REASONTREE_API_KEY", "REASONTREE_FALLBACKS", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    provider = provider_from_env()
    assert isinstance(provider, FailoverProvider)
    assert [p.model_name for p in provider.providers] == ["qwen2.5:7b", "backup:small"]


def test_failover_uses_only_transient_errors():
    class FixtureProvider:
        def __init__(self, name, error=None):
            self.name = name
            self.model_name = name + "-model"
            self.error = error
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed):
            self.calls += 1
            if self.error:
                raise self.error
            return ProviderResponse([Candidate({"answer": 42}, "done", "ok", 1.0, True)])

    from reasontree.models import SearchNode
    from reasontree.tasks.base import ReasoningTask
    task = ReasoningTask.from_question("Answer")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    primary = FixtureProvider("primary", ProviderRequestError("server busy", provider="primary", status_code=503, retryable=True))
    backup = FixtureProvider("backup")
    result = FailoverProvider([primary, backup]).propose(task, node, limit=1, temperature=0, seed=1)
    assert backup.calls == 1
    assert result.raw_metadata["failover_provider"] == "backup"

    denied = FixtureProvider("denied", ProviderRequestError("unauthorized", provider="denied", status_code=401, retryable=False))
    unused = FixtureProvider("unused")
    with pytest.raises(ProviderRequestError):
        FailoverProvider([denied, unused]).propose(task, node, limit=1, temperature=0, seed=1)
    assert unused.calls == 0


def test_inspect_hardware_has_stable_serializable_shape():
    report = inspect_hardware().to_dict()
    assert report["cpu_count"] >= 1
    assert isinstance(report["accelerators"], list)
    json.dumps(report)


def test_ollama_capability_probe_lists_models(monkeypatch):
    def fake_request(url, **kwargs):
        assert url.endswith("/api/tags")
        return {"models": [{"name": "qwen2.5:7b"}, {"name": "llama3.1:8b"}]}
    monkeypatch.setattr("reasontree.providers.capabilities.request_json", fake_request)
    result = inspect_provider(OllamaProvider()).to_dict()
    assert result["model_list_available"] is True
    assert result["selected_model_available"] is True
    assert "llama3.1:8b" in result["model_ids"]


def test_openai_capability_probe_marks_structured_features_unknown(monkeypatch):
    from reasontree.providers.openai_compatible import OpenAICompatibleProvider
    def fake_request(url, **kwargs):
        return {"data": [{"id": "local-model"}]}
    monkeypatch.setattr("reasontree.providers.capabilities.request_json", fake_request)
    result = inspect_provider(OpenAICompatibleProvider("http://127.0.0.1:1234/v1", "local-model")).to_dict()
    assert result["selected_model_available"] is True
    assert result["json_schema"] == "unknown"


def test_transformers_memory_plan_reserves_headroom(monkeypatch):
    report = {
        "platform": "Linux", "python": "3.13", "cpu_count": 8,
        "ram_total_bytes": 32 * 1024**3, "ram_available_bytes": 16 * 1024**3,
        "accelerators": [{"device": "cuda:0", "name": "Test GPU", "total_bytes": 16 * 1024**3, "available_bytes": 12 * 1024**3}],
        "torch_available": True, "torch_version": "test", "notes": [],
    }
    monkeypatch.setattr("reasontree.providers.transformers.inspect_hardware", lambda: type("Report", (), {"to_dict": lambda self: report})())
    plan = TransformersProvider("/models/not-loaded", reserve_vram_gib=2, reserve_ram_gib=4).memory_plan()
    assert plan["max_memory"][0] == "10GiB"
    assert plan["max_memory"]["cpu"] == "12GiB"
    assert plan["load_in_4bit"] is False


def test_fallback_config_rejects_inline_credentials(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'REASONTREE_PROVIDER=ollama\nREASONTREE_FALLBACKS=[{"provider":"openai-compatible","model":"backup","api_key":"inline-secret"}]\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REASONTREE_PROVIDER", raising=False)
    monkeypatch.delenv("REASONTREE_FALLBACKS", raising=False)
    with pytest.raises(ValueError, match="must not be stored"):
        provider_from_env()


def test_fallback_config_resolves_only_named_environment_credentials(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'REASONTREE_PROVIDER=ollama\nREASONTREE_FALLBACKS=[{"provider":"openai-compatible","model":"backup","base_url":"http://127.0.0.1:1234/v1","api_key_env":"BACKUP_PROVIDER_TOKEN"}]\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for name in ("REASONTREE_PROVIDER", "REASONTREE_FALLBACKS", "REASONTREE_MODEL", "REASONTREE_BASE_URL", "REASONTREE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BACKUP_PROVIDER_TOKEN", "test-token")
    provider = provider_from_env()
    assert isinstance(provider, FailoverProvider)
    assert provider.providers[1].api_key == "test-token"


def test_openai_responses_factory_and_model_catalog_probe(tmp_path, monkeypatch):
    from reasontree.providers.openai_responses import OpenAIResponsesProvider

    env_file = tmp_path / ".env"
    env_file.write_text("REASONTREE_PROVIDER=openai-responses\nREASONTREE_MODEL=fixture-model\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for name in ("REASONTREE_PROVIDER", "REASONTREE_MODEL", "REASONTREE_BASE_URL", "REASONTREE_API_KEY", "REASONTREE_FALLBACKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-token")
    provider = provider_from_env()
    assert isinstance(provider, OpenAIResponsesProvider)
    assert provider.api_key == "test-token"

    def fake_request(url, **kwargs):
        assert url.endswith("/models")
        assert kwargs["headers"]["Authorization"] == "Bearer test-token"
        return {"data": [{"id": "fixture-model"}]}

    monkeypatch.setattr("reasontree.providers.capabilities.request_json", fake_request)
    caps = inspect_provider(provider).to_dict()
    assert caps["protocol"] == "openai-responses"
    assert caps["selected_model_available"] is True


def test_local_model_weight_estimate_uses_checkpoint_index(tmp_path):
    from reasontree.providers.transformers import inspect_local_model

    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "hidden_size": 8, "intermediate_size": 16, "vocab_size": 32, "num_attention_heads": 2}), encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 12_345}, "weight_map": {}}), encoding="utf-8")
    estimate = inspect_local_model(str(tmp_path))
    assert estimate["source"] == "checkpoint-index"
    assert estimate["estimated_weight_bytes"] == 12_345
    assert estimate["path_found"] is True


def test_local_model_weight_estimate_uses_config_approximation(tmp_path):
    from reasontree.providers.transformers import inspect_local_model

    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "hidden_size": 8, "intermediate_size": 16, "vocab_size": 32, "num_attention_heads": 2}), encoding="utf-8")
    estimate = inspect_local_model(str(tmp_path), dtype="float16")
    assert estimate["source"] == "config-parameter-estimate"
    assert estimate["estimated_weight_bytes"] > 0
    assert estimate["is_approximate"] is True


def test_optional_psutil_path_reports_ram_when_sysconf_unavailable(monkeypatch):
    import sys
    from types import SimpleNamespace

    from reasontree.providers.capabilities import _memory_from_platform

    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(total=32 * 1024**3, available=9 * 1024**3)
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    assert _memory_from_platform() == (32 * 1024**3, 9 * 1024**3)


def test_transformers_8bit_memory_estimate_is_explicit(tmp_path):
    from reasontree.providers.transformers import inspect_local_model

    (tmp_path / "config.json").write_text(json.dumps({"num_parameters": 1_000_000}), encoding="utf-8")
    estimate = inspect_local_model(str(tmp_path), load_in_8bit=True)
    assert estimate["source"] == "parameter-count-8bit-estimate"
    assert estimate["estimated_weight_bytes"] == 1_100_000
    assert estimate["is_approximate"] is True


def test_transformers_rejects_conflicting_quantization_modes():
    with pytest.raises(ValueError, match="mutually exclusive"):
        TransformersProvider("/models/test", load_in_4bit=True, load_in_8bit=True)


def test_transformers_factory_accepts_dtype_and_8bit_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (
        "REASONTREE_PROVIDER", "REASONTREE_MODEL", "REASONTREE_DTYPE",
        "REASONTREE_LOAD_IN_4BIT", "REASONTREE_LOAD_IN_8BIT", "REASONTREE_FALLBACKS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("REASONTREE_PROVIDER", "transformers")
    monkeypatch.setenv("REASONTREE_MODEL", "/models/local")
    monkeypatch.setenv("REASONTREE_DTYPE", "bfloat16")
    monkeypatch.setenv("REASONTREE_LOAD_IN_8BIT", "true")
    provider = provider_from_env()
    assert isinstance(provider, TransformersProvider)
    assert provider.dtype == "bfloat16"
    assert provider.load_in_8bit is True


def test_api_key_env_reference_requires_uppercase_environment_identifier(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'REASONTREE_PROVIDER=ollama\nREASONTREE_FALLBACKS=[{"provider":"openai-compatible","model":"backup","api_key_env":"lowercase_key"}]\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for name in ("REASONTREE_PROVIDER", "REASONTREE_FALLBACKS", "REASONTREE_MODEL", "REASONTREE_BASE_URL", "REASONTREE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("lowercase_key", "nope")
    with pytest.raises(ValueError, match="uppercase environment variable"):
        provider_from_env()


def test_gemini_model_catalog_probe_sends_key_in_header_not_url(monkeypatch):
    from reasontree.providers.gemini import GeminiGenerateContentProvider

    seen = {}

    def fake_request(url, **kwargs):
        seen["url"] = url
        seen["headers"] = kwargs["headers"]
        return {"models": [{"name": "models/gemini-fixture"}]}

    monkeypatch.setattr("reasontree.providers.capabilities.request_json", fake_request)
    provider = GeminiGenerateContentProvider("gemini-fixture", "never-log-this-key")
    report = inspect_provider(provider).to_dict()
    assert report["selected_model_available"] is True
    assert "key=" not in seen["url"]
    assert "never-log-this-key" not in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "never-log-this-key"


def test_transformers_factory_clears_fallback_environment_between_cases(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (
        "REASONTREE_PROVIDER", "REASONTREE_MODEL", "REASONTREE_BASE_URL",
        "REASONTREE_API_KEY", "REASONTREE_FALLBACKS", "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "HF_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("REASONTREE_PROVIDER", "transformers")
    monkeypatch.setenv("REASONTREE_MODEL", "/models/offline")
    provider = provider_from_env()
    assert isinstance(provider, TransformersProvider)
    assert provider.model_name == "/models/offline"


def test_fallback_provider_call_budget_zero_does_not_call_provider():
    from reasontree.providers.fallback import FailoverProvider

    task = ReasoningTask.from_question("Return 42.")
    node = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)

    class CountingProvider:
        name = "counting"
        model_name = "counting-model"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed):
            self.calls += 1
            raise AssertionError("budget-zero provider must not be called")

    provider = CountingProvider()
    with pytest.raises(ProviderRequestError, match="budget is exhausted"):
        FailoverProvider([provider]).propose(
            task, node, limit=1, temperature=0, seed=1, provider_call_budget=0
        )
    assert provider.calls == 0


def test_provider_error_discards_non_finite_retry_after_values():
    for value in (float("nan"), float("inf"), float("-inf")):
        error = ProviderRequestError(
            "invalid retry-after", provider="test", retryable=True,
            retry_after_seconds=value,
        )
        assert error.retry_after_seconds is None


def test_openai_model_catalog_probe_follows_bounded_after_cursor(monkeypatch):
    from reasontree.providers.openai_responses import OpenAIResponsesProvider

    urls = []

    def fake_request(url, **kwargs):
        urls.append(url)
        if len(urls) == 1:
            return {"data": [{"id": "model-one"}], "has_more": True, "last_id": "model-one"}
        return {"data": [{"id": "model-target"}], "has_more": False, "last_id": "model-target"}

    monkeypatch.setattr("reasontree.providers.capabilities.request_json", fake_request)
    report = inspect_provider(OpenAIResponsesProvider(model_name="model-target")).to_dict()
    assert urls == ["https://api.openai.com/v1/models", "https://api.openai.com/v1/models?after=model-one"]
    assert report["selected_model_available"] is True
    assert report["model_ids"] == ["model-one", "model-target"]


def test_anthropic_model_catalog_uses_after_id_cursor(monkeypatch):
    from reasontree.providers.anthropic import AnthropicProvider

    urls = []

    def fake_request(url, **kwargs):
        urls.append(url)
        if len(urls) == 1:
            return {"data": [{"id": "claude-one"}], "has_more": True, "last_id": "claude-one"}
        return {"data": [{"id": "claude-target"}], "has_more": False, "last_id": "claude-target"}

    monkeypatch.setattr("reasontree.providers.capabilities.request_json", fake_request)
    report = inspect_provider(AnthropicProvider("claude-target", "test-key")).to_dict()
    assert urls[1].endswith("&after_id=claude-one")
    assert report["selected_model_available"] is True


def test_gemini_model_catalog_uses_page_token_cursor(monkeypatch):
    from reasontree.providers.gemini import GeminiGenerateContentProvider

    urls = []

    def fake_request(url, **kwargs):
        urls.append(url)
        if len(urls) == 1:
            return {"models": [{"name": "models/first"}], "nextPageToken": "page-2"}
        return {"models": [{"name": "models/target"}]}

    monkeypatch.setattr("reasontree.providers.capabilities.request_json", fake_request)
    report = inspect_provider(GeminiGenerateContentProvider("target", "fake-key")).to_dict()
    assert urls[1].endswith("&pageToken=page-2")
    assert "key=" not in urls[0]
    assert report["selected_model_available"] is True


def test_provider_factory_uses_vendor_specific_compatible_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (
        "REASONTREE_PROVIDER", "REASONTREE_MODEL", "REASONTREE_BASE_URL",
        "REASONTREE_API_KEY", "REASONTREE_FALLBACKS", "OPENAI_API_KEY",
        "GROQ_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("REASONTREE_PROVIDER", "openai-compatible")
    monkeypatch.setenv("REASONTREE_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("REASONTREE_MODEL", "provider-model")
    monkeypatch.setenv("GROQ_API_KEY", "groq-fixture-secret")
    provider = provider_from_env()
    assert provider.api_key == "groq-fixture-secret"


def test_provider_request_error_keeps_zero_provider_attempts():
    error = ProviderRequestError("budget is exhausted", provider="test", provider_attempts=0)
    assert error.provider_attempts == 0


def test_openai_model_catalog_url_accepts_full_endpoint_configuration():
    from reasontree.providers.capabilities import _openai_models_url

    assert _openai_models_url("https://api.example.com/v1") == "https://api.example.com/v1/models"
    assert _openai_models_url("https://api.example.com/v1/chat/completions") == "https://api.example.com/v1/models"
    assert _openai_models_url("https://api.example.com/v1/responses") == "https://api.example.com/v1/models"


def test_failover_answer_reports_no_supported_adapter_as_zero_attempts():
    provider = FailoverProvider([object()])
    assert provider.supports_direct_answer is False
    task = ReasoningTask.from_question("Answer")
    with pytest.raises(ProviderRequestError) as caught:
        provider.answer(task, temperature=0, seed=1)
    assert caught.value.provider_attempts == 0
