"""Local Hugging Face Transformers adapter with conservative device-memory planning."""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reasontree.models import Candidate, ProviderResponse, SearchNode
from reasontree.prompts import build_direct_messages, build_messages, parse_candidate_payload
from reasontree.providers.capabilities import inspect_hardware
from reasontree.tasks.base import ReasoningTask


def _format_gib(value: int) -> str:
    return f"{max(1, int(value // (1024 ** 3)))}GiB"


def _model_snapshot_path(model_name: str) -> Path | None:
    """Resolve a local path or an already-cached Hugging Face snapshot without network access."""
    candidate = Path(model_name).expanduser()
    if candidate.exists():
        return candidate
    if "/" not in model_name or model_name.startswith(("http://", "https://")):
        return None
    cache_root = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub")).expanduser()
    repo_dir = cache_root / ("models--" + model_name.replace("/", "--")) / "snapshots"
    if not repo_dir.is_dir():
        return None
    snapshots = sorted((item for item in repo_dir.iterdir() if item.is_dir()), key=lambda item: item.stat().st_mtime, reverse=True)
    return snapshots[0] if snapshots else None


def _estimate_parameter_count(config: dict[str, Any]) -> int | None:
    for key in ("num_parameters", "n_parameters", "parameter_count", "num_params"):
        value = config.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    hidden = config.get("hidden_size") or config.get("d_model")
    layers = config.get("num_hidden_layers") or config.get("n_layer") or config.get("num_layers")
    intermediate = config.get("intermediate_size") or config.get("ffn_dim") or config.get("n_inner")
    vocab = config.get("vocab_size")
    heads = config.get("num_attention_heads") or config.get("n_head")
    kv_heads = config.get("num_key_value_heads") or heads
    if (
        isinstance(hidden, bool) or not isinstance(hidden, int) or hidden <= 0
        or isinstance(layers, bool) or not isinstance(layers, int) or layers <= 0
        or isinstance(intermediate, bool) or not isinstance(intermediate, int) or intermediate <= 0
        or isinstance(vocab, bool) or not isinstance(vocab, int) or vocab <= 0
        or isinstance(heads, bool) or not isinstance(heads, int) or heads <= 0
        or isinstance(kv_heads, bool) or not isinstance(kv_heads, int) or kv_heads <= 0
    ):
        return None
    head_dim = config.get("head_dim")
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
        head_dim = hidden // heads
    kv_width = kv_heads * head_dim
    # Approximate decoder-only transformer weights: embedding + per-layer attention/MLP.
    attention = 2 * hidden * hidden + 2 * hidden * kv_width
    mlp = 3 * hidden * intermediate
    embedding = vocab * hidden * (2 if config.get("tie_word_embeddings") is False else 1)
    return int(embedding + layers * (attention + mlp))


def inspect_local_model(
    model_name: str, *, dtype: str = "auto", load_in_4bit: bool = False, load_in_8bit: bool = False
) -> dict[str, Any]:
    """Estimate weight footprint using local checkpoint files or a model config.

    It never downloads weights. Safetensors/bin index metadata is preferred; config
    parameter counts are explicitly marked approximate.
    """
    snapshot = _model_snapshot_path(model_name)
    if snapshot is None or not snapshot.is_dir():
        return {"source": "unavailable", "estimated_weight_bytes": None, "parameter_count": None, "path_found": bool(snapshot)}
    config: dict[str, Any] = {}
    config_path = snapshot / "config.json"
    if config_path.is_file():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                config = loaded
        except (OSError, json.JSONDecodeError):
            config = {}
    parameter_count = _estimate_parameter_count(config)
    checkpoint_bytes: int | None = None
    source = "unknown"
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = snapshot / index_name
        if index_path.is_file():
            try:
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
                total_size = (index_data.get("metadata") or {}).get("total_size")
                if isinstance(total_size, int) and total_size > 0:
                    checkpoint_bytes = total_size
                    source = "checkpoint-index"
                    break
            except (OSError, json.JSONDecodeError):
                pass
    if checkpoint_bytes is None:
        weight_files: list[Path] = []
        for pattern in ("*.safetensors", "pytorch_model*.bin", "*.pt"):
            weight_files.extend(path for path in snapshot.glob(pattern) if path.is_file() and not path.name.endswith(".index.json"))
        if weight_files:
            checkpoint_bytes = sum(path.stat().st_size for path in set(weight_files))
            source = "checkpoint-files"
    estimated_bytes = checkpoint_bytes
    if load_in_4bit and parameter_count:
        estimated_bytes = int(parameter_count * 0.60)  # approximate quantization metadata included
        source = "parameter-count-4bit-estimate"
    elif load_in_8bit and parameter_count:
        estimated_bytes = int(parameter_count * 1.10)  # scales/metadata add overhead
        source = "parameter-count-8bit-estimate"
    elif estimated_bytes is None and parameter_count:
        bytes_per_param = {"float16": 2, "bfloat16": 2, "float32": 4}.get(dtype, 2)
        estimated_bytes = parameter_count * bytes_per_param
        source = "config-parameter-estimate"
    return {
        "source": source,
        "snapshot_path": str(snapshot),
        "parameter_count": parameter_count,
        "estimated_weight_bytes": estimated_bytes,
        "estimated_weight_gib": round(estimated_bytes / 1024**3, 3) if estimated_bytes is not None else None,
        "path_found": True,
        "is_approximate": source in {"config-parameter-estimate", "parameter-count-4bit-estimate", "parameter-count-8bit-estimate"},
    }


@dataclass(slots=True)
class TransformersProvider:
    """Load a causal model in-process without a remote inference server.

    Local weights are only loaded when the first request arrives. Device memory is
    capped below detected free memory to leave headroom for the OS and KV cache.
    """

    model_name: str
    device_map: str = "auto"
    local_files_only: bool = True
    trust_remote_code: bool = False
    timeout_seconds: float = 0.0
    max_output_tokens: int = 1400
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    offload_folder: str | None = None
    reserve_vram_gib: float = 1.5
    reserve_ram_gib: float = 2.0
    dtype: str = "auto"
    name: str = "transformers-local"
    _tokenizer: Any = field(default=None, init=False, repr=False)
    _model: Any = field(default=None, init=False, repr=False)
    _torch: Any = field(default=None, init=False, repr=False)
    _load_report: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _load_lock: Any = field(default_factory=threading.RLock, init=False, repr=False)
    _generation_lock: Any = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must be a local model path or Hugging Face id")
        if isinstance(self.max_output_tokens, bool) or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        if not math.isfinite(self.reserve_vram_gib) or self.reserve_vram_gib < 0:
            raise ValueError("reserve_vram_gib must be finite and non-negative")
        if not math.isfinite(self.reserve_ram_gib) or self.reserve_ram_gib < 0:
            raise ValueError("reserve_ram_gib must be finite and non-negative")
        if self.dtype not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError("dtype must be auto, float16, bfloat16, or float32")
        if self.load_in_4bit and self.load_in_8bit:
            raise ValueError("load_in_4bit and load_in_8bit are mutually exclusive")

    def memory_plan(self) -> dict[str, Any]:
        report = inspect_hardware().to_dict()
        caps: dict[str | int, str] = {}
        usable_accelerator_bytes = 0
        for index, device in enumerate(report.get("accelerators", [])):
            dev_id = str(device.get("device", ""))
            if dev_id.startswith("cuda") and device.get("available_bytes"):
                budget = int(device["available_bytes"] - self.reserve_vram_gib * (1024 ** 3))
                if budget > 0:
                    cuda_index = index
                    if ":" in dev_id:
                        try:
                            cuda_index = int(dev_id.split(":", 1)[1])
                        except ValueError:
                            cuda_index = index
                    caps[cuda_index] = _format_gib(budget)
                    usable_accelerator_bytes += budget
        ram_available = report.get("ram_available_bytes")
        usable_ram_bytes = 0
        if isinstance(ram_available, int):
            ram_budget = int(ram_available - self.reserve_ram_gib * (1024 ** 3))
            if ram_budget > 0:
                caps["cpu"] = _format_gib(ram_budget)
                usable_ram_bytes = ram_budget
        model_info = inspect_local_model(
            self.model_name, dtype=self.dtype, load_in_4bit=self.load_in_4bit, load_in_8bit=self.load_in_8bit
        )
        estimated_bytes = model_info.get("estimated_weight_bytes")
        combined_budget = usable_accelerator_bytes + usable_ram_bytes
        if isinstance(estimated_bytes, int) and combined_budget:
            fit_assessment = "weights_within_detected_budget" if estimated_bytes <= combined_budget else "weights_exceed_detected_budget"
        else:
            fit_assessment = "unknown"
        notes = [
            "max_memory caps reserve headroom for the OS and other processes.",
            "The fit assessment compares weight bytes only; KV cache, activations, fragmentation and concurrent processes need additional memory.",
            "A model may still fail to load even when estimated weights fit the detected budget.",
            "4-bit/8-bit loading requires bitsandbytes, a supported accelerator and compatible quantization kernels.",
        ]
        if fit_assessment == "weights_exceed_detected_budget":
            notes.append("Estimated weights exceed the combined detected GPU/CPU budget. Choose a smaller/quantized model or use a runtime with explicit offload support.")
        if model_info.get("source") == "unavailable":
            notes.append("Weights were not found in a local path or known Hugging Face cache. No network download was performed for this estimate.")
        return {
            "model": self.model_name,
            "device_map": self.device_map,
            "max_memory": caps,
            "load_in_4bit": self.load_in_4bit,
            "load_in_8bit": self.load_in_8bit,
            "dtype": self.dtype,
            "offload_folder": self.offload_folder,
            "reserve_vram_gib": self.reserve_vram_gib,
            "reserve_ram_gib": self.reserve_ram_gib,
            "usable_accelerator_bytes": usable_accelerator_bytes,
            "usable_ram_bytes": usable_ram_bytes,
            "model_estimate": model_info,
            "fit_assessment": fit_assessment,
            "hardware": report,
            "notes": notes,
        }

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Direct local model loading requires the optional dependencies. "
                "Install with: pip install 'reasontree[local-transformers]'"
            ) from exc
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
                trust_remote_code=self.trust_remote_code,
            )
            model_kwargs: dict[str, Any] = {
                "local_files_only": self.local_files_only,
                "trust_remote_code": self.trust_remote_code,
                "device_map": self.device_map,
                "low_cpu_mem_usage": True,
            }
            dtype_map = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }
            if self.dtype == "auto":
                model_kwargs["torch_dtype"] = "auto"
            else:
                model_kwargs["torch_dtype"] = dtype_map[self.dtype]
            plan = self.memory_plan()
            if plan["max_memory"] and self.device_map == "auto":
                model_kwargs["max_memory"] = plan["max_memory"]
            if self.offload_folder:
                Path(self.offload_folder).expanduser().mkdir(parents=True, exist_ok=True)
                model_kwargs["offload_folder"] = str(Path(self.offload_folder).expanduser())
            if self.load_in_4bit or self.load_in_8bit:
                try:
                    import importlib.util
                    if importlib.util.find_spec("bitsandbytes") is None:
                        raise ImportError("bitsandbytes package is not installed")
                    from transformers import BitsAndBytesConfig
                except (ImportError, ModuleNotFoundError) as exc:
                    raise RuntimeError("4-bit/8-bit quantized loading requires bitsandbytes. Install with: pip install 'reasontree[local-transformers,quantization]'.") from exc
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=self.load_in_4bit, load_in_8bit=self.load_in_8bit
                )
            model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
            model.eval()
        except Exception as exc:
            if isinstance(exc, RuntimeError) and str(exc).startswith("4-bit/8-bit quantized loading"):
                raise
            raise RuntimeError(
                f"could not load local model {self.model_name!r}: {type(exc).__name__}: {exc}"
            ) from exc
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._load_report = {
            "device_map": getattr(model, "hf_device_map", None),
            "memory_plan": plan,
            "quantized_4bit": self.load_in_4bit,
            "quantized_8bit": self.load_in_8bit,
        }

    def propose(self, task: ReasoningTask, node: SearchNode, *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        messages = build_messages(task, node, limit=limit, temperature=temperature, seed=seed)
        return self._generate(messages, limit=limit, temperature=temperature, seed=seed, cancellation_token=cancellation_token)

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        return self._generate(build_direct_messages(task), limit=1, temperature=temperature, seed=seed)

    def _generate(self, messages: list[dict[str, str]], *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        self._load()
        torch = self._torch
        tokenizer = self._tokenizer
        try:
            if getattr(tokenizer, "chat_template", None):
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt = "\n\n".join(f"{message['role'].upper()}: {message['content']}" for message in messages) + "\n\nASSISTANT:"
            inputs = tokenizer(prompt, return_tensors="pt")
            input_device = self._model.get_input_embeddings().weight.device
            inputs = {key: value.to(input_device) for key, value in inputs.items()}
            generation: dict[str, Any] = {
                "max_new_tokens": self.max_output_tokens,
                "num_return_sequences": limit,
                "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if temperature > 0:
                generation.update({"do_sample": True, "temperature": max(temperature, 1e-5), "top_p": 0.95})
            else:
                num_beams = max(1, limit)
                generation.update({"do_sample": False, "num_beams": num_beams})
                if num_beams > 1:
                    generation["early_stopping"] = True
            if cancellation_token is not None:
                from transformers import StoppingCriteria, StoppingCriteriaList
                class _CancelGeneration(StoppingCriteria):
                    def __call__(self, input_ids, scores, **kwargs):
                        return cancellation_token.cancelled
                generation["stopping_criteria"] = StoppingCriteriaList([_CancelGeneration()])
            # Generation mutates global RNG state and model caches. Serialize access per
            # provider and restore RNG state after seeded generation for deterministic,
            # composable use in the local API's worker threads.
            devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            with self._generation_lock:
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    if devices:
                        torch.cuda.manual_seed_all(seed)
                    with torch.inference_mode():
                        outputs = self._model.generate(**inputs, **generation)
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            prompt_length = inputs["input_ids"].shape[-1]
            generated = outputs[:, prompt_length:]
            eos_id = tokenizer.eos_token_id
            eos_ids: set[int] = set()
            if isinstance(eos_id, int) and not isinstance(eos_id, bool):
                eos_ids.add(eos_id)
            elif isinstance(eos_id, (list, tuple)):
                eos_ids.update(item for item in eos_id if isinstance(item, int) and not isinstance(item, bool))
            output_token_count = 0
            texts = []
            for sequence in generated:
                token_ids = sequence.tolist()
                if eos_ids:
                    stop_pos = next((pos for pos, tok in enumerate(token_ids) if tok in eos_ids), None)
                    if stop_pos is not None:
                        token_ids = token_ids[: stop_pos + 1]
                output_token_count += len(token_ids)
                texts.append(tokenizer.decode(token_ids, skip_special_tokens=True))
        except Exception as exc:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            raise RuntimeError(f"local model generation failed: {type(exc).__name__}: {exc}") from exc
        candidates: list[Candidate] = []
        for content in texts:
            try:
                parsed = parse_candidate_payload(content, limit=limit)
                candidates.extend(Candidate(**item) for item in parsed)
            except (ValueError, TypeError):
                continue
            if len(candidates) >= limit:
                break
        if not candidates:
            raise RuntimeError("local model returned no valid structured candidates")
        return ProviderResponse(
            candidates=candidates[:limit],
            output_tokens=output_token_count,
            input_tokens=int(prompt_length),
            raw_metadata={"provider": self.name, "model": self.model_name, "load_report": self._load_report},
        )
