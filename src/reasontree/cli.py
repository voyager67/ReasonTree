"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

from reasontree.cancellation import CancellationToken
from reasontree.datasets import convert_file, load_and_verify_manifest
from reasontree.engine import ReasoningEngine
from reasontree.evaluation import load_dataset, run_benchmark
from reasontree.models import SearchConfig
from reasontree.providers.capabilities import inspect_hardware, inspect_provider
from reasontree.providers.factory import provider_from_env
from reasontree.research import run_research_experiment
from reasontree.storage import save_json_atomic
from reasontree.tasks.base import ReasoningTask
from reasontree.tasks.factory import create_domain_task, list_domains
from reasontree.tasks.game24 import Game24Task, RuleBased24Provider


def _config(args: argparse.Namespace) -> SearchConfig:
    return SearchConfig(
        strategy=args.strategy,
        max_depth=args.max_depth,
        max_nodes=args.max_nodes,
        branching_factor=args.branching_factor,
        beam_width=args.beam_width,
        mcts_iterations=args.iterations,
        temperature=args.temperature,
        random_seed=args.seed,
        exploration_constant=args.exploration_constant,
        max_runtime_seconds=args.timeout,
        max_provider_calls=args.max_provider_calls,
        max_backtracks=args.max_backtracks,
        mcts_rollout_depth=args.rollout_depth,
        mcts_rollout_candidates=args.rollout_candidates,
        rollout_policy=args.rollout_policy,
        adaptive_pruning=not args.no_adaptive_pruning,
        pruning_delta=args.pruning_delta,
        diversity_weight=args.diversity_weight,
        value_estimator=args.value_estimator,
        task_value_weight=args.task_value_weight,
        backup_policy=args.backup_policy,
        discount_gamma=args.discount_gamma,
        candidate_ranking=args.candidate_ranking,
        diversity_mode=args.diversity_mode,
        provider_max_retries=args.provider_max_retries,
        provider_retry_backoff_seconds=args.provider_retry_backoff,
        checkpoint_interval=args.checkpoint_interval,
        stop_on_first_solution=not args.continue_after_solution,
    )


def _print_result(result: dict, *, verbose: bool = False) -> None:
    metrics = result["metrics"]
    print(f"Status: {result['status']} | Verification: {result['verification']}")
    print(f"Task: {result['task_name']} | Strategy: {result['strategy']}")
    print(
        "Search: {tree_nodes} nodes, {provider_calls} provider calls, depth {max_depth_reached}, "
        "{duration_seconds:.2f}s".format(**metrics)
    )
    print(
        f"Search control: {metrics.get('backtracks', 0)} backtracks, "
        f"{metrics.get('pruned_candidates', 0)} pruned candidates, "
        f"{metrics.get('rollout_calls', 0)} rollout calls / "
        f"{metrics.get('rollout_steps', 0)} rollout steps"
    )
    print(f"Stop reason: {result['stop_reason']}")
    print("\nBest path:")
    for step in result["solution_path"]:
        print(f"  [{step['id']}] depth={step['depth']} score={step['score']:.3f} — {step['action']}")
        if step.get("summary"):
            print(f"      {step['summary']}")
        if verbose:
            print("      state=" + json.dumps(step["state"], ensure_ascii=False, sort_keys=True))
    if verbose:
        print("\nSearch tree:")
        for node in result["nodes"]:
            print(
                f"  {'  ' * node['depth']}{node['id']} score={node['score']:.3f} "
                f"visits={node['visits']} terminal={node['terminal']} "
                f"action={node['action']}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reasontree",
        description="Local-first Tree-of-Thought search workbench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_search_flags(command: argparse.ArgumentParser) -> None:
        command.add_argument("--strategy", choices=("bfs", "dfs", "beam", "mcts"), default="beam")
        command.add_argument("--max-depth", type=int, default=6)
        command.add_argument("--max-nodes", type=int, default=100)
        command.add_argument("--branching-factor", type=int, default=4)
        command.add_argument("--beam-width", type=int, default=4)
        command.add_argument("--iterations", type=int, default=50)
        command.add_argument("--temperature", type=float, default=0.2)
        command.add_argument("--exploration-constant", type=float, default=1.414)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--timeout", type=float, default=120.0)
        command.add_argument("--max-provider-calls", type=int, default=1_000)
        command.add_argument("--max-backtracks", type=int, default=1_000)
        command.add_argument("--rollout-depth", type=int, default=3)
        command.add_argument("--rollout-candidates", type=int, default=3)
        command.add_argument("--rollout-policy", choices=("best", "sample", "softmax"), default="best")
        command.add_argument("--value-estimator", choices=("task", "provider", "hybrid", "max"), default="hybrid")
        command.add_argument("--task-value-weight", type=float, default=0.7)
        command.add_argument("--backup-policy", choices=("mean", "max", "discounted_mean"), default="mean")
        command.add_argument("--discount-gamma", type=float, default=0.95)
        command.add_argument("--candidate-ranking", choices=("mmr", "score", "novelty"), default="mmr")
        command.add_argument("--diversity-mode", choices=("lexical", "structural", "combined"), default="combined")
        command.add_argument("--provider-max-retries", type=int, default=2)
        command.add_argument("--provider-retry-backoff", type=float, default=0.2)
        command.add_argument("--checkpoint-interval", type=int, default=5)
        command.add_argument("--continue-after-solution", action="store_true")
        command.add_argument("--checkpoint", type=Path, help="Atomic checkpoint path for cancellation/recovery/resume.")
        command.add_argument("--resume-from", type=Path, help="Resume from a compatible ReasonTree checkpoint.")
        command.add_argument("--no-adaptive-pruning", action="store_true")
        command.add_argument("--pruning-delta", type=float, default=0.35)
        command.add_argument("--diversity-weight", type=float, default=0.15)
        command.add_argument("--verbose", action="store_true")

    solve = sub.add_parser("solve", help="Solve a custom reasoning task using the configured model.")
    solve.add_argument("task", help="The task or question to reason about.")
    solve.add_argument("--goal", default="Produce a correct, concise answer supported by verifiable steps.")
    solve.add_argument("--constraint", action="append", default=[])
    solve.add_argument("--save", type=Path, help="Explicit path to save the full JSON search trace.")
    add_search_flags(solve)

    demo = sub.add_parser("demo", help="Run an offline, deterministic Game-of-24 search demo (no model required).")
    demo.add_argument("--numbers", nargs="+", type=int, default=[2, 8, 8, 14])
    demo.add_argument("--save", type=Path, help="Explicit path to save the full JSON search trace.")
    add_search_flags(demo)
    demo.set_defaults(strategy="mcts", max_nodes=1500, branching_factor=100, iterations=500)

    domain = sub.add_parser("solve-domain", help="Solve a built-in verified domain task from a JSON payload.")
    domain.add_argument("domain", help="Built-in or registered plugin domain ID.")
    domain.add_argument("--discover-plugins", action="store_true", help="Import installed trusted entry-point plugins.")
    domain.add_argument("payload", type=Path, help="JSON file containing the domain-specific task input.")
    domain.add_argument("--save", type=Path, help="Explicit path to save the full JSON search trace.")
    add_search_flags(domain)

    benchmark = sub.add_parser("benchmark", help="Compare a one-call baseline with a configured ToT strategy.")
    benchmark.add_argument("dataset", type=Path, help="JSONL benchmark dataset.")
    benchmark.add_argument("--output", type=Path, required=True, help="Path for benchmark JSON report.")
    add_search_flags(benchmark)

    research = sub.add_parser("research", help="Run paired, budget-matched strategy comparisons with statistical analysis.")
    research.add_argument("dataset", type=Path, help="ReasonTree JSONL dataset.")
    research.add_argument("--output", type=Path, required=True, help="Path for the research experiment report.")
    research.add_argument("--strategies", default="bfs,dfs,beam,mcts", help="Comma-separated strategies.")
    research.add_argument("--seeds", default="42,43,44", help="Comma-separated integer seeds.")
    research.add_argument("--repetitions", type=int, default=1)
    research.add_argument("--master-seed", type=int, default=2026)
    research.add_argument("--bootstrap-samples", type=int, default=2000)
    research.add_argument("--ablations", type=Path, help="Optional JSON file mapping ablation names to policy overrides.")
    research.add_argument("--no-direct-baseline", action="store_true")
    research.add_argument("--discover-plugins", action="store_true", help="Import installed trusted domain entry points.")
    add_search_flags(research)

    datasets = sub.add_parser("datasets", help="Offline benchmark dataset utilities.")
    dataset_sub = datasets.add_subparsers(dest="dataset_command", required=True)
    convert = dataset_sub.add_parser("convert", help="Convert an existing source JSONL file to ReasonTree JSONL; no download occurs.")
    convert.add_argument("format", choices=("gsm8k", "math", "logiqa", "logiqa-text", "humaneval"))
    convert.add_argument("input", type=Path)
    convert.add_argument("output", type=Path)
    convert.add_argument("--split", required=True, help="Explicit source split label (train, validation or test).")
    convert.add_argument("--limit", type=int)
    convert.add_argument("--source-url", help="Upstream dataset URL (must not contain credentials, query or fragment).")
    convert.add_argument("--source-revision", help="Upstream commit/revision or dataset version.")
    convert.add_argument("--license-id", help="License declared by the source; recorded as operator-supplied and unverified.")

    domains_cmd = sub.add_parser("domains", help="List available built-in and registered domain verifiers.")
    domains_cmd.add_argument("--discover-plugins", action="store_true", help="Import installed trusted entry-point plugins.")

    serve = sub.add_parser("serve", help="Start the optional browser workbench on localhost.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)

    sub.add_parser("providers", help="Show supported provider configuration modes.")
    sub.add_parser("inspect", help="Inspect the configured provider capabilities and local hardware without loading model weights.")
    sub.add_parser("hardware", help="Report available CPU, RAM and accelerator information.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "domains":
        print(json.dumps({"domains": list_domains(discover_plugins=args.discover_plugins)}, indent=2))
        return 0
    if args.command == "datasets":
        try:
            path = convert_file(
                args.format, args.input, args.output, split=args.split, limit=args.limit,
                source_url=args.source_url, source_revision=args.source_revision,
                license_id=args.license_id,
            )
            manifest = path.with_suffix(path.suffix + ".manifest.json")
            print(f"Converted dataset written to: {path}")
            print(f"Dataset provenance manifest: {manifest}")
            return 0
        except (ValueError, OSError) as exc:
            print(f"dataset conversion failed: {exc}", file=sys.stderr)
            return 2
    if args.command == "providers":
        print("ollama                  Native local Ollama API")
        print("openai-compatible       OpenAI Chat Completions API (LM Studio, vLLM, llama.cpp, hosted vendors)")
        print("openai-responses        Native OpenAI Responses API")
        print("anthropic               Native Anthropic Messages API")
        print("gemini                  Google Gemini Interactions API")
        print("gemini-generate-content Legacy Gemini GenerateContent API")
        print("huggingface             Hugging Face Inference Providers Router")
        print("transformers            Direct local Hugging Face Transformers weights (optional extra)")
        print("python-module           Trusted custom Python provider adapter")
        print("Credentials stay in the local process environment or local .env file.")
        return 0
    if args.command == "hardware":
        print(json.dumps(inspect_hardware().to_dict(), indent=2))
        return 0
    if args.command == "inspect":
        try:
            provider = provider_from_env()
            if hasattr(provider, "providers") and isinstance(provider.providers, list):
                primary_provider = provider.providers[0]
                inspection = inspect_provider(primary_provider).to_dict()
                inspection["fallback_providers"] = [{"provider": p.name, "model": p.model_name} for p in provider.providers[1:]]
            else:
                primary_provider = provider
                inspection = inspect_provider(primary_provider).to_dict()
            if hasattr(primary_provider, "memory_plan"):
                inspection["local_memory_plan"] = primary_provider.memory_plan()
            inspection["hardware"] = inspect_hardware().to_dict()
            print(json.dumps(inspection, indent=2))
            return 0
        except Exception as exc:
            print(f"provider inspection failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print("Install the optional API dependencies: pip install 'reasontree[api]'", file=sys.stderr)
            return 2
        if args.host not in {"127.0.0.1", "localhost", "::1"}:
            print(
                "error: ReasonTree serves loopback interfaces only (127.0.0.1, localhost, ::1) "
                "because the local API has no authentication.",
                file=sys.stderr,
            )
            return 2
        uvicorn.run("reasontree.api:app", host=args.host, port=args.port, reload=False)
        return 0

    try:
        config = _config(args)
        task: ReasoningTask
        if args.command == "demo":
            task = Game24Task.create(args.numbers)
            provider = RuleBased24Provider()
        elif args.command == "solve":
            task = ReasoningTask.from_question(
                args.task,
                goal=args.goal,
                constraints=tuple(args.constraint),
            )
            provider = provider_from_env()
        elif args.command == "solve-domain":
            payload_data = json.loads(
                args.payload.read_text(encoding="utf-8"),
                parse_constant=lambda bad: (_ for _ in ()).throw(ValueError(f"non-finite JSON value: {bad}")),
            )
            task = create_domain_task(args.domain, payload_data, discover_plugins=args.discover_plugins)
            provider = provider_from_env()
        elif args.command == "benchmark":
            dataset = load_dataset(args.dataset)
            provider = provider_from_env()
            report = run_benchmark(dataset, provider, config)
            destination = save_json_atomic(args.output, report)
            print(json.dumps(report["metrics"], indent=2))
            print(f"Benchmark report: {destination}")
            return 0
        elif args.command == "research":
            # Validate the converted dataset and its provenance before constructing
            # a provider or making any potentially billable model request.
            dataset = load_dataset(args.dataset)
            provenance = load_and_verify_manifest(args.dataset, expected_records=len(dataset))
            provider = provider_from_env()
            strategies = tuple(item.strip() for item in args.strategies.split(",") if item.strip())
            seeds = tuple(int(item.strip()) for item in args.seeds.split(",") if item.strip())
            ablations = json.loads(args.ablations.read_text(encoding="utf-8"), parse_constant=lambda bad: (_ for _ in ()).throw(ValueError(f"non-finite JSON value: {bad}"))) if args.ablations else None
            report = run_research_experiment(
                dataset, provider, config, strategies=strategies, seeds=seeds,
                repetitions=args.repetitions, ablations=ablations,
                include_direct_baseline=not args.no_direct_baseline,
                master_seed=args.master_seed, bootstrap_samples=args.bootstrap_samples,
                discover_plugins=getattr(args, "discover_plugins", False),
                dataset_provenance=provenance,
            )
            destination = save_json_atomic(args.output, report)
            print(json.dumps(report["summary"], indent=2))
            print(f"Research report: {destination}")
            return 0
        else:
            parser.error(f"Unsupported command: {args.command}")
        token = CancellationToken()
        install_sigint = threading.current_thread() is threading.main_thread()
        previous_sigint = signal.getsignal(signal.SIGINT) if install_sigint else None
        if install_sigint:
            signal.signal(signal.SIGINT, lambda _signum, _frame: token.cancel("SIGINT received; stopping after the current provider operation."))
        try:
            engine = ReasoningEngine(provider, config=config, checkpoint_path=args.checkpoint)
            result = engine.solve(task, cancellation_token=token, resume_from=args.resume_from)
        finally:
            if install_sigint and previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)
        payload = {
            **result.to_dict(),
            "provider": provider.name,
            "model": provider.model_name,
            "configuration": {
                "strategy": config.strategy,
                "max_depth": config.max_depth,
                "max_nodes": config.max_nodes,
                "branching_factor": config.branching_factor,
                "beam_width": config.beam_width,
                "mcts_iterations": config.mcts_iterations,
                "random_seed": config.random_seed,
                "max_provider_calls": config.max_provider_calls,
                "max_backtracks": config.max_backtracks,
                "mcts_rollout_depth": config.mcts_rollout_depth,
                "mcts_rollout_candidates": config.mcts_rollout_candidates,
                "rollout_policy": config.rollout_policy,
                "adaptive_pruning": config.adaptive_pruning,
                "pruning_delta": config.pruning_delta,
                "diversity_weight": config.diversity_weight,
                "value_estimator": config.value_estimator,
                "task_value_weight": config.task_value_weight,
                "backup_policy": config.backup_policy,
                "discount_gamma": config.discount_gamma,
                "candidate_ranking": config.candidate_ranking,
                "diversity_mode": config.diversity_mode,
                "provider_max_retries": config.provider_max_retries,
                "checkpoint_interval": config.checkpoint_interval,
                "stop_on_first_solution": config.stop_on_first_solution,
            },
        }
        _print_result(payload, verbose=args.verbose)
        if args.save:
            print(f"Trace saved: {save_json_atomic(args.save, payload)}")
        return 130 if result.status == "cancelled" else (0 if result.status != "error" else 1)
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
