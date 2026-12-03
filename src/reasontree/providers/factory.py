"""Environment-driven provider construction with optional explicit failover."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from reasontree.providers.anthropic import AnthropicProvider
from reasontree.providers.environment import load_env_file
from reasontree.providers.fallback import FailoverProvider
from reasontree.providers.gemini import GeminiGenerateContentProvider, GeminiInteractionsProvider
from reasontree.providers.huggingface import HuggingFaceRouterProvider
from reasontree.providers.module import provider_from_module
from reasontree.providers.ollama import OllamaProvider
from reasontree.providers.openai_compatible import OpenAICompatibleProvider
from reasontree.providers.openai_responses import OpenAIResponsesProvider
from reasontree.providers.transformers import TransformersProvider


def _secret(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def _build_provider(settings: dict[str, Any], *, prefix: str = "REASONTREE_") -> Any:
    kind = str(settings.get("provider", "ollama")).strip().lower()
    model = str(settings.get("model", "qwen2.5:7b")).strip()
    timeout = float(settings.get("timeout_seconds", os.getenv(prefix + "TIMEOUT_SECONDS", "120")))
    max_tokens = int(settings.get("max_output_tokens", os.getenv(prefix + "MAX_OUTPUT_TOKENS", "1400")))
    structured = str(settings.get("structured_output", os.getenv(prefix + "STRUCTURED_OUTPUT", "auto"))).lower()
    base_url = str(settings.get("base_url", ""))

    if kind == "ollama":
        return OllamaProvider(
            base_url=base_url or os.getenv(prefix + "BASE_URL", "http://127.0.0.1:11434"),
            model_name=model, timeout_seconds=timeout, max_output_tokens=max_tokens,
            structured_output=structured,
        )
    if kind in {"openai-responses", "openai-native"}:
        return OpenAIResponsesProvider(
            base_url=base_url or os.getenv(prefix + "BASE_URL", "https://api.openai.com/v1"),
            model_name=model, api_key=str(settings.get("api_key", "")) or _secret(prefix + "API_KEY", "OPENAI_API_KEY"),
            timeout_seconds=timeout, max_output_tokens=max_tokens, structured_output=structured,
        )
    if kind in {"openai", "openai-compatible", "vllm", "lm-studio", "llama-cpp", "llamacpp"}:
        api_key = str(settings.get("api_key", "")) or _secret(prefix + "API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "TOGETHER_API_KEY", "DEEPSEEK_API_KEY", "FIREWORKS_API_KEY", "CEREBRAS_API_KEY", "AZURE_OPENAI_API_KEY", "MISTRAL_API_KEY", "PERPLEXITY_API_KEY", "XAI_API_KEY", "COHERE_API_KEY", "NEBIUS_API_KEY")
        return OpenAICompatibleProvider(
            base_url=base_url or os.getenv(prefix + "BASE_URL", "http://127.0.0.1:1234/v1"),
            model_name=model, api_key=api_key, timeout_seconds=timeout,
            max_output_tokens=max_tokens, structured_output=structured,
        )
    if kind == "anthropic":
        return AnthropicProvider(
            model_name=model, api_key=str(settings.get("api_key", "")) or _secret(prefix + "API_KEY", "ANTHROPIC_API_KEY"),
            base_url=base_url or os.getenv(prefix + "BASE_URL", "https://api.anthropic.com"),
            timeout_seconds=timeout, max_output_tokens=max_tokens, structured_output=structured,
        )
    if kind in {"gemini", "gemini-interactions", "google-gemini"}:
        return GeminiInteractionsProvider(
            model_name=model, api_key=str(settings.get("api_key", "")) or _secret(prefix + "API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
            base_url=base_url or os.getenv(prefix + "BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
            timeout_seconds=timeout, max_output_tokens=max_tokens, structured_output=structured,
        )
    if kind in {"gemini-generate-content", "gemini-legacy"}:
        return GeminiGenerateContentProvider(
            model_name=model, api_key=str(settings.get("api_key", "")) or _secret(prefix + "API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
            base_url=base_url or os.getenv(prefix + "BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
            timeout_seconds=timeout, max_output_tokens=max_tokens, structured_output=structured,
        )
    if kind in {"huggingface", "hf-router", "huggingface-router"}:
        return HuggingFaceRouterProvider(
            model_name=model, api_key=str(settings.get("api_key", "")) or _secret(prefix + "API_KEY", "HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN"),
            base_url=base_url or os.getenv(prefix + "BASE_URL", "https://router.huggingface.co/v1"),
            timeout_seconds=timeout, max_output_tokens=max_tokens, structured_output=structured,
        )
    if kind == "python-module":
        return provider_from_module()
    if kind in {"transformers", "local-transformers"}:
        return TransformersProvider(
            model_name=model,
            device_map=str(settings.get("device_map", os.getenv(prefix + "DEVICE_MAP", "auto"))),
            local_files_only=bool(settings.get("local_files_only", os.getenv(prefix + "HF_LOCAL_FILES_ONLY", "true").lower() in {"1", "true", "yes"})),
            trust_remote_code=bool(settings.get("trust_remote_code", os.getenv(prefix + "TRUST_REMOTE_CODE", "false").lower() in {"1", "true", "yes"})),
            max_output_tokens=max_tokens,
            load_in_4bit=bool(settings.get("load_in_4bit", os.getenv(prefix + "LOAD_IN_4BIT", "false").lower() in {"1", "true", "yes"})),
            load_in_8bit=bool(settings.get("load_in_8bit", os.getenv(prefix + "LOAD_IN_8BIT", "false").lower() in {"1", "true", "yes"})),
            offload_folder=str(settings.get("offload_folder", os.getenv(prefix + "OFFLOAD_FOLDER", ""))) or None,
            reserve_vram_gib=float(settings.get("reserve_vram_gib", os.getenv(prefix + "RESERVE_VRAM_GIB", "1.5"))),
            reserve_ram_gib=float(settings.get("reserve_ram_gib", os.getenv(prefix + "RESERVE_RAM_GIB", "2.0"))),
            dtype=str(settings.get("dtype", os.getenv(prefix + "DTYPE", "auto"))),
        )
    raise ValueError("unsupported provider; choose ollama, openai-compatible, openai-responses, anthropic, gemini, gemini-generate-content, huggingface, transformers, or python-module")


def provider_from_env() -> Any:
    load_env_file()
    kind = os.getenv("REASONTREE_PROVIDER", "ollama").strip().lower()
    settings = {
        "provider": kind,
        "model": os.getenv("REASONTREE_MODEL", "qwen2.5:7b"),
        "base_url": os.getenv("REASONTREE_BASE_URL", ""),
        "api_key": _secret(*(("REASONTREE_API_KEY", "OPENAI_API_KEY") if kind in {"openai", "openai-compatible", "openai-responses", "openai-native"} else ("REASONTREE_API_KEY",))),
    }
    primary = _build_provider(settings)
    fallbacks_raw = os.getenv("REASONTREE_FALLBACKS", "").strip()
    if not fallbacks_raw:
        return primary
    try:
        fallback_specs = json.loads(fallbacks_raw)
    except json.JSONDecodeError as exc:
        raise ValueError("REASONTREE_FALLBACKS must be a JSON array of provider configurations") from exc
    if not isinstance(fallback_specs, list) or len(fallback_specs) > 5:
        raise ValueError("REASONTREE_FALLBACKS must be a JSON array with at most five fallback providers")
    providers = [primary]
    for item in fallback_specs:
        if not isinstance(item, dict):
            raise ValueError("each fallback provider configuration must be an object")
        fallback_item = dict(item)
        if "api_key" in fallback_item:
            raise ValueError("fallback credentials must not be stored in REASONTREE_FALLBACKS; use api_key_env to reference an environment variable")
        key_env = fallback_item.pop("api_key_env", None)
        if key_env is not None:
            if not isinstance(key_env, str) or re.fullmatch(r"[A-Z_][A-Z0-9_]*", key_env) is None:
                raise ValueError("api_key_env must be an uppercase environment variable name")
            fallback_item["api_key"] = _secret(key_env)
            if not fallback_item["api_key"]:
                raise ValueError(f"fallback credential environment variable {key_env} is not set")
        providers.append(_build_provider(fallback_item, prefix="REASONTREE_FALLBACK_"))
    return FailoverProvider(providers)
