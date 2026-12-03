"""Optional localhost-only HTTP API and browser workbench."""

from __future__ import annotations

import ipaddress
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from reasontree import __version__
from reasontree.cancellation import CancellationToken
from reasontree.engine import ReasoningEngine
from reasontree.models import SearchConfig
from reasontree.providers.capabilities import inspect_hardware, inspect_provider
from reasontree.providers.factory import provider_from_env
from reasontree.tasks import create_domain_task, list_domains
from reasontree.tasks.base import ReasoningTask

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - exercised only without the API extra
    raise RuntimeError(
        "The local API requires optional dependencies. Install with: pip install 'reasontree[api]'"
    ) from exc


class SearchOptions(BaseModel):
    strategy: Literal["bfs", "dfs", "beam", "mcts"] = "beam"
    max_depth: int = Field(default=6, ge=1, le=30)
    max_nodes: int = Field(default=60, ge=1, le=2_000_000)
    branching_factor: int = Field(default=4, ge=1, le=20)
    beam_width: int = Field(default=4, ge=1, le=50)
    mcts_iterations: int = Field(default=40, ge=1, le=2_000)
    exploration_constant: float = Field(default=1.414, ge=0, le=10)
    temperature: float = Field(default=0.2, ge=0, le=2)
    random_seed: int = Field(default=42, ge=-(2**31), le=2**31 - 1)
    max_runtime_seconds: float = Field(default=120, gt=0, le=86_400)
    max_provider_calls: int = Field(default=1_000, ge=1, le=10_000_000)
    max_backtracks: int = Field(default=1_000, ge=1, le=100_000)
    mcts_rollout_depth: int = Field(default=3, ge=1, le=20)
    mcts_rollout_candidates: int = Field(default=3, ge=1, le=20)
    rollout_policy: Literal["best", "sample", "softmax"] = "best"
    value_estimator: Literal["task", "provider", "hybrid", "max"] = "hybrid"
    task_value_weight: float = Field(default=0.7, ge=0, le=1)
    backup_policy: Literal["mean", "max", "discounted_mean"] = "mean"
    discount_gamma: float = Field(default=0.95, ge=0, le=1)
    candidate_ranking: Literal["mmr", "score", "novelty"] = "mmr"
    diversity_mode: Literal["lexical", "structural", "combined"] = "combined"
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    checkpoint_interval: int = Field(default=5, ge=1, le=100)
    provider_retry_backoff_seconds: float = Field(default=0.2, ge=0, le=10)
    stop_on_first_solution: bool = True
    adaptive_pruning: bool = True
    pruning_delta: float = Field(default=0.35, ge=0, le=1)
    diversity_weight: float = Field(default=0.15, ge=0, le=1)


class SolveRequest(SearchOptions):
    task: str = Field(min_length=5, max_length=10_000)
    goal: str = Field(default="Produce a correct, concise answer supported by verifiable steps.", max_length=2_000)
    constraints: list[str] = Field(default_factory=list, max_length=20)


class DomainSolveRequest(SearchOptions):
    domain: str = Field(min_length=2, max_length=64)
    payload: dict[str, Any]


app = FastAPI(
    title="ReasonTree API",
    description="Local-first, model-agnostic Tree-of-Thought search and verified-domain workbench.",
    version=__version__,
    docs_url="/api/docs",
    redoc_url=None,
)


def _model_dump(model: BaseModel, *, exclude_none: bool = False) -> dict[str, Any]:
    dumper = getattr(model, "model_dump", None)
    if callable(dumper):
        return dict(dumper(exclude_none=exclude_none))
    legacy_dumper = getattr(model, "dict", None)
    if callable(legacy_dumper):
        return dict(legacy_dumper(exclude_none=exclude_none))
    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def _model_fields(model_cls: type[BaseModel]) -> set[str]:
    fields_map = getattr(model_cls, "model_fields", None)
    if fields_map is not None:
        return set(fields_map)
    legacy_fields = getattr(model_cls, "__fields__", None)
    if legacy_fields is not None:
        return set(legacy_fields)
    raise TypeError(f"Unsupported model class: {model_cls.__name__}")


def _is_loopback_client(host: str | None) -> bool:
    if not host:
        return False
    normalized = host.strip().lower()
    if normalized in {"localhost", "testclient"}:
        return True
    try:
        address = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped.is_loopback
    return False


def _search_config(request: SearchOptions) -> SearchConfig:
    return SearchConfig(
        strategy=request.strategy, max_depth=request.max_depth, max_nodes=request.max_nodes,
        branching_factor=request.branching_factor, beam_width=request.beam_width,
        mcts_iterations=request.mcts_iterations, exploration_constant=request.exploration_constant,
        temperature=request.temperature, random_seed=request.random_seed,
        max_runtime_seconds=request.max_runtime_seconds,
        max_provider_calls=request.max_provider_calls, max_backtracks=request.max_backtracks,
        mcts_rollout_depth=request.mcts_rollout_depth,
        mcts_rollout_candidates=request.mcts_rollout_candidates,
        rollout_policy=request.rollout_policy, value_estimator=request.value_estimator,
        task_value_weight=request.task_value_weight, backup_policy=request.backup_policy,
        discount_gamma=request.discount_gamma, candidate_ranking=request.candidate_ranking,
        diversity_mode=request.diversity_mode, provider_max_retries=request.provider_max_retries,
        provider_retry_backoff_seconds=request.provider_retry_backoff_seconds,
        checkpoint_interval=request.checkpoint_interval,
        stop_on_first_solution=request.stop_on_first_solution,
        adaptive_pruning=request.adaptive_pruning,
        pruning_delta=request.pruning_delta, diversity_weight=request.diversity_weight,
    )


def _execute(task: ReasoningTask, request: SearchOptions) -> dict[str, Any]:
    provider = provider_from_env()
    result = ReasoningEngine(provider, config=_search_config(request)).solve(task)
    if result.status == "error":
        raise HTTPException(status_code=502, detail=result.stop_reason)
    return {"provider": provider.name, "model": provider.model_name, **result.to_dict()}


@dataclass
class _RunRecord:
    run_id: str
    task: ReasoningTask
    options: SearchOptions
    token: CancellationToken
    checkpoint_path: Path
    status: str = "queued"
    result: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    resume_from: Path | None = None


_RUN_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="reasontree")
_RUN_LOCK = threading.RLock()
_RUNS: dict[str, _RunRecord] = {}
_MAX_RETAINED_RUNS = 40


def _run_worker(run_id: str) -> None:
    with _RUN_LOCK:
        record = _RUNS[run_id]
        record.status = "running"

    def collect_event(event: dict[str, Any]) -> None:
        with _RUN_LOCK:
            record.events.append(event)
            if len(record.events) > 500:
                del record.events[: len(record.events) - 500]

    try:
        provider = provider_from_env()
        engine = ReasoningEngine(
            provider,
            config=_search_config(record.options),
            on_event=collect_event,
            checkpoint_path=record.checkpoint_path,
        )
        result = engine.solve(
            record.task,
            cancellation_token=record.token,
            resume_from=record.resume_from,
        )
        payload = {"provider": provider.name, "model": provider.model_name, **result.to_dict()}
        with _RUN_LOCK:
            record.result = payload
            record.status = result.status
    except Exception as exc:
        with _RUN_LOCK:
            record.error = f"{type(exc).__name__}: {exc}"
            record.status = "error"


def _schedule_run(
    task: ReasoningTask,
    options: SearchOptions,
    *,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    with _RUN_LOCK:
        active = sum(item.status in {"queued", "running"} for item in _RUNS.values())
        if active >= 8:
            raise HTTPException(status_code=429, detail="Local run queue is full; wait for an active run to finish.")
        while len(_RUNS) >= _MAX_RETAINED_RUNS:
            removable = next((key for key, value in _RUNS.items() if value.status not in {"queued", "running"}), None)
            if removable is None:
                raise HTTPException(status_code=429, detail="Too many retained local run records.")
            del _RUNS[removable]
        run_id = uuid.uuid4().hex[:16]
        checkpoint_dir = Path.home() / ".reasontree" / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        try:
            checkpoint_dir.chmod(0o700)
        except OSError:
            pass
        record = _RunRecord(
            run_id=run_id, task=task, options=options, token=CancellationToken(),
            checkpoint_path=checkpoint_dir / f"{run_id}.json", resume_from=resume_from,
        )
        _RUNS[run_id] = record
        _RUN_EXECUTOR.submit(_run_worker, run_id)
        return {
            "run_id": run_id,
            "status": record.status,
            "checkpoint_path": str(record.checkpoint_path),
            "poll_url": f"/api/runs/{run_id}",
            "cancel_url": f"/api/runs/{run_id}/cancel",
        }


class ResumeBudgets(BaseModel):
    max_nodes: int | None = Field(default=None, ge=1, le=2_000_000)
    max_provider_calls: int | None = Field(default=None, ge=1, le=10_000_000)
    max_backtracks: int | None = Field(default=None, ge=1, le=100_000)
    max_runtime_seconds: float | None = Field(default=None, gt=0, le=86_400)
    max_depth: int | None = Field(default=None, ge=1, le=30)
    mcts_iterations: int | None = Field(default=None, ge=1, le=2_000)


@app.middleware("http")
async def local_request_guard(request, call_next):
    """Reject non-loopback clients, non-loopback Host headers, and cross-origin API requests."""
    client_host = request.client.host if request.client is not None else None
    if not _is_loopback_client(client_host):
        return JSONResponse(status_code=403, content={"detail": "ReasonTree accepts loopback clients only."})
    host_header = request.headers.get("host", "")
    try:
        parsed_host = urlsplit("//" + host_header)
        hostname = (parsed_host.hostname or "").lower()
    except ValueError:
        return JSONResponse(status_code=403, content={"detail": "ReasonTree accepts loopback hosts only."})
    if hostname not in {"127.0.0.1", "localhost", "::1"}:
        return JSONResponse(status_code=403, content={"detail": "ReasonTree accepts loopback hosts only."})
    if request.url.path.startswith("/api/"):
        origin = request.headers.get("origin")
        if origin:
            try:
                parsed_origin = urlsplit(origin)
            except ValueError:
                return JSONResponse(status_code=403, content={"detail": "Cross-origin API requests are not allowed."})
            if parsed_origin.netloc.lower() != host_header.lower() or parsed_origin.scheme != request.url.scheme:
                return JSONResponse(status_code=403, content={"detail": "Cross-origin API requests are not allowed."})
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'"
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "reasontree", "version": __version__}


@app.get("/api/domains")
def domains(discover_plugins: bool = False) -> dict[str, Any]:
    # Third-party plugin imports execute trusted installed Python. They are never
    # loaded implicitly; the operator must opt in via the query parameter.
    return {
        "domains": list_domains(discover_plugins=discover_plugins),
        "verification_boundary": (
            "Verification is domain-specific. Scientific evidence mode checks traceability and "
            "calculations, not source authenticity, causality, or scientific truth. "
            "The restricted Python AST domain is not arbitrary Python; sandboxed_python uses "
            "a Docker OS sandbox and fails closed if its runtime/image is unavailable."
        ),
        "plugin_policy": "Installed entry-point plugins are trusted executable Python and load only when discovery is explicitly requested.",
    }


@app.get("/api/config")
def config() -> dict[str, str]:
    try:
        provider = provider_from_env()
        return {"provider": provider.name, "model": provider.model_name}
    except Exception as exc:
        return {"provider": "unconfigured", "model": "", "error": str(exc)}


@app.get("/api/providers")
def provider_catalog() -> dict[str, Any]:
    return {
        "providers": [
            {"id": "ollama", "kind": "local-server", "description": "Ollama local chat runtime", "credential": "optional"},
            {"id": "openai-compatible", "kind": "hosted-or-local", "description": "OpenAI Chat Completions-compatible servers such as LM Studio, vLLM and llama.cpp", "credential": "provider-specific"},
            {"id": "openai-responses", "kind": "hosted-api", "description": "Native OpenAI Responses API", "credential": "OPENAI_API_KEY"},
            {"id": "anthropic", "kind": "hosted-api", "description": "Native Anthropic Messages API", "credential": "ANTHROPIC_API_KEY"},
            {"id": "gemini", "kind": "hosted-api", "description": "Google Gemini Interactions API", "credential": "GEMINI_API_KEY or GOOGLE_API_KEY"},
            {"id": "gemini-generate-content", "kind": "hosted-api", "description": "Legacy Gemini GenerateContent compatibility adapter", "credential": "GEMINI_API_KEY or GOOGLE_API_KEY"},
            {"id": "huggingface", "kind": "hosted-router", "description": "Hugging Face Inference Providers router", "credential": "HF_TOKEN"},
            {"id": "transformers", "kind": "local-weights", "description": "Direct local Hugging Face Transformers inference", "credential": "optional for cached/local models"},
            {"id": "python-module", "kind": "custom", "description": "Trusted user-written Python adapter", "credential": "adapter-managed"},
        ],
        "configuration": "Set provider, model, base URL and credentials in the local .env file. Secrets are never returned by this API.",
    }


@app.get("/api/hardware")
def hardware() -> dict[str, Any]:
    return inspect_hardware().to_dict()


@app.get("/api/capabilities")
def capabilities() -> dict[str, Any]:
    try:
        provider = provider_from_env()
        if hasattr(provider, "providers") and isinstance(provider.providers, list):
            primary = inspect_provider(provider.providers[0])
            result = primary.to_dict()
            result["fallback_providers"] = [
                {"provider": item.name, "model": item.model_name}
                for item in provider.providers[1:]
            ]
        else:
            result = inspect_provider(provider).to_dict()
        result["hardware"] = inspect_hardware().to_dict()
        inspected_provider = provider.providers[0] if hasattr(provider, "providers") and isinstance(provider.providers, list) else provider
        if hasattr(inspected_provider, "memory_plan"):
            result["local_memory_plan"] = inspected_provider.memory_plan()
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not inspect configured provider: {type(exc).__name__}: {exc}") from exc


@app.post("/api/solve")
def solve(request: SolveRequest) -> dict[str, Any]:
    try:
        task = ReasoningTask.from_question(request.task, goal=request.goal, constraints=tuple(request.constraints))
        return _execute(task, request)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Reasoning run failed: {type(exc).__name__}: {exc}") from exc


@app.post("/api/runs")
def start_run(request: SolveRequest) -> dict[str, Any]:
    try:
        task = ReasoningTask.from_question(request.task, goal=request.goal, constraints=tuple(request.constraints))
        return _schedule_run(task, request)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/runs/domain")
def start_domain_run(request: DomainSolveRequest) -> dict[str, Any]:
    try:
        encoded = json.dumps(request.payload, allow_nan=False)
        if len(encoded.encode("utf-8")) > 1_000_000:
            raise HTTPException(status_code=413, detail="Domain payload exceeds the 1 MB limit.")
        return _schedule_run(create_domain_task(request.domain, request.payload, discover_plugins=False), request)
    except HTTPException:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid {request.domain} payload: {exc}") from exc


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    with _RUN_LOCK:
        record = _RUNS.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found or expired from the local run registry.")
        return {
            "run_id": record.run_id,
            "status": record.status,
            "result": record.result,
            "error": record.error,
            "events": list(record.events[-100:]),
            "checkpoint_path": str(record.checkpoint_path) if record.checkpoint_path.exists() else None,
            "cancellation_requested": record.token.cancelled,
        }


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: str) -> dict[str, Any]:
    with _RUN_LOCK:
        record = _RUNS.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found or expired from the local run registry.")
        if record.status not in {"queued", "running"}:
            return {"run_id": run_id, "status": record.status, "cancelled": False}
        record.token.cancel("Cancellation requested through the local ReasonTree API.")
        return {"run_id": run_id, "status": record.status, "cancelled": True}


@app.post("/api/runs/{run_id}/resume")
def resume_run(run_id: str, budgets: ResumeBudgets | None = None) -> dict[str, Any]:
    with _RUN_LOCK:
        record = _RUNS.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found or expired from the local run registry.")
        if record.status in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Cannot resume a run that is still active.")
        if not record.checkpoint_path.exists():
            raise HTTPException(status_code=409, detail="No checkpoint is available for this run.")
        overrides = _model_dump(budgets, exclude_none=True) if budgets else {}
        old_values = _model_dump(record.options)
        for key, value in overrides.items():
            if value < old_values[key]:
                raise HTTPException(status_code=400, detail=f"Resumed {key} cannot be lower than its previous limit.")
        old_values.update(overrides)
        option_fields = _model_fields(SearchOptions)
        options = SearchOptions(**{k: v for k, v in old_values.items() if k in option_fields})
        return _schedule_run(record.task, options, resume_from=record.checkpoint_path)


@app.post("/api/solve-domain")
def solve_domain(request: DomainSolveRequest, discover_plugins: bool = False) -> dict[str, Any]:
    try:
        encoded = json.dumps(request.payload, allow_nan=False)
        if len(encoded.encode("utf-8")) > 1_000_000:
            raise HTTPException(status_code=413, detail="Domain payload exceeds the 1 MB limit.")
        task = create_domain_task(request.domain, request.payload, discover_plugins=discover_plugins)
        return _execute(task, request)
    except HTTPException:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid {request.domain} payload: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Reasoning run failed: {type(exc).__name__}: {exc}") from exc


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parent / "web" / "index.html")
