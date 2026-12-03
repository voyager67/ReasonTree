"""Provider capability discovery and local hardware inspection."""

from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlencode

from reasontree.providers.base import ProviderCapabilities
from reasontree.providers.http import request_json


@dataclass(slots=True)
class DeviceMemory:
    device: str
    name: str
    total_bytes: int | None
    available_bytes: int | None


@dataclass(slots=True)
class HardwareReport:
    platform: str
    python: str
    cpu_count: int
    ram_total_bytes: int | None
    ram_available_bytes: int | None
    accelerators: list[DeviceMemory] = field(default_factory=list)
    torch_available: bool = False
    torch_version: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _memory_from_sysconf() -> tuple[int | None, int | None]:
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        return None, None
    try:
        page = sysconf("SC_PAGE_SIZE")
        total = page * sysconf("SC_PHYS_PAGES")
        available = page * sysconf("SC_AVPHYS_PAGES")
        return int(total), int(available)
    except (AttributeError, OSError, ValueError):
        return None, None


def _memory_from_platform() -> tuple[int | None, int | None]:
    """Use optional psutil, then platform APIs when sysconf is unavailable."""
    try:
        import psutil
        memory = psutil.virtual_memory()
        return int(memory.total), int(memory.available)
    except ImportError:
        pass
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            windll = getattr(ctypes, "windll", None)
            if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys), int(status.ullAvailPhys)
        except Exception:
            return None, None

    if platform.system() == "Darwin":
        try:
            total_raw = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, timeout=1.5
            ).strip()
            total = int(total_raw)
            vm_text = subprocess.check_output(
                ["vm_stat"], text=True, timeout=1.5, stderr=subprocess.DEVNULL
            )
            page_match = re.search(r"page size of (\d+) bytes", vm_text)
            page_size = int(page_match.group(1)) if page_match else 4096
            counts = []
            for label in ("Pages free", "Pages inactive", "Pages speculative"):
                match = re.search(rf"{re.escape(label)}:\s+(\d+)", vm_text)
                if match:
                    counts.append(int(match.group(1)))
            available = sum(counts) * page_size if counts else None
            return total, available
        except (OSError, ValueError, subprocess.SubprocessError):
            return None, None
    return None, None


def inspect_hardware() -> HardwareReport:
    total, available = _memory_from_sysconf()
    if total is None or available is None:
        fallback_total, fallback_available = _memory_from_platform()
        total = total if total is not None else fallback_total
        available = available if available is not None else fallback_available
    report = HardwareReport(
        platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        python=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        ram_total_bytes=total,
        ram_available_bytes=available,
    )
    try:
        import torch  # optional
        report.torch_available = True
        report.torch_version = str(torch.__version__)
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                try:
                    props = torch.cuda.get_device_properties(index)
                    free, device_total = torch.cuda.mem_get_info(index)
                    report.accelerators.append(DeviceMemory(
                        device=f"cuda:{index}", name=str(props.name),
                        total_bytes=int(device_total), available_bytes=int(free),
                    ))
                except Exception as exc:  # pragma: no cover - hardware-specific
                    report.notes.append(f"Could not inspect CUDA device {index}: {type(exc).__name__}")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            report.accelerators.append(DeviceMemory(device="mps", name="Apple Metal", total_bytes=None, available_bytes=None))
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and callable(getattr(xpu, "is_available", None)) and xpu.is_available():
            try:
                for index in range(xpu.device_count()):
                    props = xpu.get_device_properties(index)
                    total_bytes = getattr(props, "total_memory", None)
                    available_bytes = None
                    if callable(getattr(xpu, "mem_get_info", None)):
                        free, total_from_runtime = xpu.mem_get_info(index)
                        total_bytes = total_from_runtime
                        available_bytes = free
                    report.accelerators.append(DeviceMemory(
                        device=f"xpu:{index}", name=str(getattr(props, "name", f"Intel XPU {index}")),
                        total_bytes=int(total_bytes) if total_bytes is not None else None,
                        available_bytes=int(available_bytes) if available_bytes is not None else None,
                    ))
            except Exception as exc:  # pragma: no cover - hardware-specific
                report.notes.append(f"Could not inspect Intel XPU devices: {type(exc).__name__}")
    except ImportError:
        report.notes.append("PyTorch is not installed; accelerator inspection is unavailable until the local-transformers extra is installed.")
    except Exception as exc:  # pragma: no cover - environment-specific
        report.notes.append(f"Accelerator inspection failed: {type(exc).__name__}")
    return report


def _match_model(ids: list[str], wanted: str) -> bool | None:
    if not ids:
        return None
    return wanted in ids


def _openai_models_url(base_url: str) -> str:
    """Resolve /models from either a base URL or a full compatible endpoint URL."""
    base = base_url.rstrip("/")
    for suffix in ("/chat/completions", "/responses"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base + "/models"


def _read_cursor_catalog(
    url: str,
    *,
    provider: str,
    headers: dict[str, str],
    timeout_seconds: float,
    collection_key: str,
    item_key: str,
    prefix: str = "",
    cursor_param: str = "after",
    max_pages: int = 5,
) -> tuple[list[str], bool]:
    """Read a bounded cursor-based model catalog without assuming one-page results."""
    ids: list[str] = []
    cursor: str | None = None
    available = False
    seen_cursors: set[str] = set()
    for _ in range(max_pages):
        page_url = url
        if cursor:
            separator = "&" if "?" in page_url else "?"
            page_url += separator + urlencode({cursor_param: cursor})
        body = request_json(
            page_url, provider=provider, method="GET", headers=headers,
            timeout_seconds=timeout_seconds,
        )
        available = True
        entries = body.get(collection_key, [])
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and entry.get(item_key):
                    value = str(entry[item_key])
                    if prefix and value.startswith(prefix):
                        value = value[len(prefix):]
                    if value and value not in ids:
                        ids.append(value)
        has_more = bool(body.get("has_more") or body.get("nextPageToken"))
        next_cursor = body.get("last_id") if body.get("has_more") else body.get("nextPageToken")
        if not has_more or not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    return ids, available


def inspect_provider(provider: Any, *, timeout_seconds: float = 5.0) -> ProviderCapabilities:
    """Probe only read-only model/catalog endpoints; never returns credentials."""
    name = str(getattr(provider, "name", type(provider).__name__))
    model = str(getattr(provider, "model_name", ""))
    if name == "provider-failover" and hasattr(provider, "providers") and isinstance(provider.providers, list) and provider.providers:
        primary_caps = inspect_provider(provider.providers[0], timeout_seconds=timeout_seconds)
        fallback_desc = ", ".join(
            f"{getattr(item, 'name', type(item).__name__)}/{getattr(item, 'model_name', 'unknown')}"
            for item in provider.providers[1:]
        )
        if fallback_desc:
            primary_caps.notes.append(f"Configured failover providers: {fallback_desc}.")
        return primary_caps
    caps = ProviderCapabilities(provider=name, model=model, protocol="unknown")

    if name == "ollama":
        caps.protocol = "ollama-chat"
        caps.chat = "supported"
        caps.structured_json = "supported"
        try:
            body = request_json(provider.base_url + "/api/tags", provider=name, method="GET", timeout_seconds=timeout_seconds)
            ids = [str(item.get("name")) for item in body.get("models", []) if isinstance(item, dict) and item.get("name")]
            caps.model_ids = ids[:100]
            caps.model_list_available = True
            caps.selected_model_available = model in ids
            if not caps.selected_model_available:
                caps.notes.append("Configured model was not found in Ollama's local model tags. Pull it or correct REASONTREE_MODEL.")
        except Exception as exc:
            caps.notes.append(f"Model catalog probe unavailable: {type(exc).__name__}: {exc}")
        return caps

    if name in {"anthropic"}:
        caps.protocol = "anthropic-messages"
        caps.chat = "supported"
        caps.json_schema = "supported"
        try:
            ids, caps.model_list_available = _read_cursor_catalog(
                provider.base_url + "/v1/models?limit=100", provider=name,
                headers={"x-api-key": provider.api_key, "anthropic-version": provider.api_version, "Accept": "application/json"},
                timeout_seconds=timeout_seconds, collection_key="data", item_key="id",
                cursor_param="after_id",
            )
            caps.model_ids = ids[:500]
            caps.selected_model_available = _match_model(ids, model)
        except Exception as exc:
            caps.notes.append(f"Anthropic model-list probe unavailable: {type(exc).__name__}: {exc}")
        caps.notes.append("Model-level context and output limits are not inferred; consult the provider's model catalog.")
        return caps

    if name in {"gemini-interactions", "gemini-generate-content"}:
        caps.protocol = "gemini-interactions" if name == "gemini-interactions" else "gemini-generate-content"
        caps.chat = "supported"
        caps.json_schema = "supported"
        try:
            ids, caps.model_list_available = _read_cursor_catalog(
                provider.base_url + "/models?pageSize=100", provider=name,
                headers={"x-goog-api-key": provider.api_key, "Accept": "application/json"},
                timeout_seconds=timeout_seconds, collection_key="models", item_key="name",
                prefix="models/", cursor_param="pageToken",
            )
            caps.model_ids = ids[:500]
            caps.selected_model_available = _match_model(ids, model)
        except Exception as exc:
            caps.notes.append(f"Gemini model-list probe unavailable: {type(exc).__name__}: {exc}")
        return caps

    if name == "huggingface-router":
        caps.protocol = "huggingface-openai-compatible-router"
        caps.chat = "supported"
        try:
            body = request_json(provider.endpoint.replace("/chat/completions", "/models"), provider=name, method="GET", headers={"Authorization": f"Bearer {provider.api_key}", "Accept": "application/json"}, timeout_seconds=timeout_seconds)
            entries = body.get("data", [])
            ids = [str(item.get("id")) for item in entries if isinstance(item, dict) and item.get("id")]
            caps.model_ids = ids[:100]
            caps.model_list_available = True
            caps.selected_model_available = _match_model(ids, model)
            for item in entries:
                if isinstance(item, dict) and item.get("id") == model:
                    providers = item.get("providers") or []
                    caps.json_schema = "supported" if any(p.get("supports_structured_output") for p in providers if isinstance(p, dict)) else "unknown"
                    if providers:
                        caps.notes.append(f"Router lists {len(providers)} provider route(s) for this model.")
                    break
        except Exception as exc:
            caps.notes.append(f"Hugging Face Router model-list probe unavailable: {type(exc).__name__}: {exc}")
        return caps

    if name == "openai-responses":
        caps.protocol = "openai-responses"
        caps.chat = "supported"
        try:
            url = _openai_models_url(provider.base_url)
            headers = {"Accept": "application/json"}
            if getattr(provider, "api_key", ""):
                headers["Authorization"] = f"Bearer {provider.api_key}"
            ids, caps.model_list_available = _read_cursor_catalog(
                url, provider=name, headers=headers, timeout_seconds=timeout_seconds,
                collection_key="data", item_key="id", cursor_param="after",
            )
            caps.model_ids = ids[:500]
            caps.selected_model_available = _match_model(ids, model)
        except Exception as exc:
            caps.notes.append(f"OpenAI model-list probe unavailable: {type(exc).__name__}: {exc}")
        caps.notes.append("Responses API supports structured outputs for compatible models; exact model-level support is not inferred by this read-only probe.")
        return caps

    if name in {"openai-compatible", "provider-failover"}:
        caps.protocol = "openai-chat-completions"
        caps.chat = "supported"
        try:
            url = _openai_models_url(provider.base_url)
            headers = {"Accept": "application/json"}
            if getattr(provider, "api_key", ""):
                headers["Authorization"] = f"Bearer {provider.api_key}"
            ids, caps.model_list_available = _read_cursor_catalog(
                url, provider=name, headers=headers, timeout_seconds=timeout_seconds,
                collection_key="data", item_key="id",
            )
            caps.model_ids = ids[:500]
            caps.selected_model_available = _match_model(ids, model)
        except Exception as exc:
            caps.notes.append(f"Endpoint model-list probe unavailable: {type(exc).__name__}: {exc}")
        caps.notes.append("OpenAI-compatible endpoints vary; JSON-schema and tools support must be verified against the selected server/model.")
        return caps

    if name == "transformers-local":
        caps.protocol = "huggingface-transformers-local"
        caps.chat = "supported"
        caps.structured_json = "supported"
        caps.notes.append("Weights have not been loaded during this inspection.")
        if os.path.exists(model):
            caps.selected_model_available = True
        else:
            caps.selected_model_available = None
            caps.notes.append("Model path may be a remote Hub ID or a cache entry; availability is not verified without loading metadata.")
        return caps

    caps.protocol = "custom-python-provider"
    caps.notes.append("Custom provider capabilities are unknown unless the adapter implements its own inspection method.")
    return caps
