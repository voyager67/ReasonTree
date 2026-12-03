# Changelog

## [Unreleased]

### Fixed
- **Tooling / CI (`pyproject.toml`, `.github/workflows/ci.yml`, `Makefile`):** Added `[tool.mypy]` configuration, `make typecheck`, and wired `mypy` and an offline CLI smoke test into CI (preserving `httpx2>=2.14,<2.15` required by Starlette/FastAPI `TestClient`).
- **OS Sandbox Harness (`tasks/sandbox.py`):** Fixed HumanEval-style `test_harness` execution order (previously checked for `check()` before executing the harness), isolated candidate and harness namespaces to prevent candidate tampering, enforced strict `bool`-vs-`int` equality in test cases, and replaced the `/tmp` `mkstemp`+`unlink` `--cidfile` race with a private `0700` temporary directory.
- **Safe Arithmetic Evaluator (`tasks/_safeexpr.py`):** Blocked oversized scientific-notation exponents prior to `Fraction` allocation and normalized `0 ** <negative>` to `ValueError("division by zero")`.
- **Search Engine & Checkpointing (`engine.py`):** Fixed DFS checkpoint LIFO frontier ordering (`[*stack, node_id]`), honored `stop_on_first_solution=False` across BFS/DFS/Beam, persisted and restored RNG state for deterministic stochastic MCTS resume, validated checkpoint graph integrity cleanly via `CheckpointError`, and precomputed diversity features in `_rank_diverse()` (O(N) instead of O(N^2)).
- **Benchmark Scoring & Prompt Parsing (`scoring.py`, `prompts.py`):** Supported signed and `\tfrac` LaTeX fractions in `normalize_answer()`, and switched fallback JSON extraction in `parse_candidate_payload()` to `json.JSONDecoder().raw_decode` scanning.
- **Research & Evaluation (`research.py`, `evaluation.py`):** Made `_ABLATION_FIELDS` disjoint from `_BUDGET_FIELDS`, guarded direct-baseline verification against tampered immutable task inputs, reported `excluded_error_trials` in pairwise comparisons, and honored `scoring_method` and domain tasks in `run_benchmark()`.
- **API, CLI & Web UI (`api.py`, `cli.py`, `web/index.html`):** Synced API version from `reasontree.__version__`, handled malformed `Host`/`Origin` headers safely in `local_request_guard`, aligned `ResumeBudgets` limits with `SearchOptions`, restricted checkpoint directory permissions to `0o700`, fixed `providerSummary` error element ID in `web/index.html`, validated datasets before provider init in `cli benchmark`, fixed failover `memory_plan` inspection in `cli inspect`, and guarded `SIGINT` registration for non-main-thread CLI invocations.
- **Restricted AST Code Verifier (`tasks/code.py`):** Enforced exponent and `0 ** <neg>` limits inside `_binary_result()` (blocking `**=` augmented-assignment DoS), implemented true Python short-circuiting for `and`/`or`, blocked `dunder` parameter names and dict unpacking (`{**d}`), and enforced strict `bool`-vs-`int` equality in test cases.
- **Domain Verifiers (`tasks/logic.py`, `tasks/sudoku.py`, `tasks/numbrix.py`, `tasks/scientific.py`, `tasks/math_reasoning.py`, `tasks/plugins.py`):** Updated `PropositionalLogicVerifier` to accept any mathematically valid counterexample (not just the first truth-table row), rejected `bool`-as-`int` in Sudoku/Numbrix transitions and goals, hardened `ScientificEvidenceVerifier` against unhashable `evidence_ids`, enforced polynomial coefficient/term budgets on addition and constant division, and added `@overload` typing on `list_domain_plugins()`.
- **Providers & Datasets (`providers/*`, `datasets.py`, `engine.py`, `web/index.html`):** Preserved `0` token counts via `parse_non_negative_int()` while rejecting `bool`/negative/non-finite counts, enforced finite timeouts across Anthropic/Gemini adapters and `validate_api_base_url()` in Ollama, unwrapped `FailoverProvider` cleanly in `inspect_provider()`, supported `list[int]` `eos_token_id` and single-beam generation in `TransformersProvider`, added `mkstemp`+`fsync` atomic writes and `NaN`/`limit<=0` rejection in `datasets.py`, forwarded `max_depth`/`mcts_iterations` on web resume, and eliminated Linux `mypy` hazards (`ctypes.windll`, `SelectorKey.fileobj`, `Literal` status/verification, `RunMetrics.to_dict`).
- **Test Isolation & Regression Suite (`tests/test_model_ecosystem.py`, `tests/test_audit_regressions.py`):** Fixed environment-variable leakage across provider factory tests and added regression tests for all audit fixes.
- **API Loopback Security & Pydantic Compatibility (`api.py`, `cli.py`):** Enforced loopback client-IP verification (`request.client.host`, including IPv4/IPv6/IPv4-mapped loopback) in `local_request_guard` so non-loopback clients cannot bypass the guard by spoofing `Host: localhost`, refused non-loopback `--host` binding in `reasontree serve`, avoided Pydantic v2 deprecation warnings by lazily checking `model_fields` before `__fields__`, and moved `reasontree.*` imports above the optional FastAPI `try`/`except` block to satisfy Ruff `E402`.
- **Web UI, Safe Evaluator & Checkpoint Hardening (`web/index.html`, `tasks/_safeexpr.py`, `engine.py`):** Displayed error status and `stop_reason` in `#errorBox` when async runs end with `status === "error"`, reset `#resumeButton` on new search submissions, moved `from typing import Any` to the top of `_safeexpr.py` (`E402`/`I001`), rejected checkpoints with a non-null root `parent_id` or parent-pointer cycles, and expanded the offline regression suite to 217 passing tests (1 live Docker integration test skipped when Docker/image is unavailable).
- **Cross-Platform Windows Support & Type Safety (`tasks/sandbox.py`, `providers/*`, `cli.py`, `datasets.py`, `scoring.py`, `research.py`, `tasks/code.py`, `tasks/math_reasoning.py`):** Replaced POSIX-only `selectors` pipe handling in `DockerSandboxRunner._run_limited()` with bounded cross-platform reader/writer threads, guarded POSIX `resource` inside `_RUNNER` for direct Windows unit tests, resolved all 35 `mypy` diagnostics and remaining `ruff` `I001` warnings (0 errors across all 43 source files on Windows 11 and Linux), and refreshed `README.md` with live local workbench captures and platform-specific setup instructions.


## 0.5.0 — Phase 3 verification and research evaluation

- Added OS-isolated Python candidate execution through Docker with networking disabled, a read-only root filesystem, non-root execution, dropped capabilities, bounded CPU/RAM/PIDs/wall time/output, no host mounts, and fail-closed behavior when Docker or the configured image is unavailable.
- Added HumanEval-style `check(candidate)` harness support alongside explicit test-case execution; retained the restricted in-process AST interpreter as a distinct, intentionally limited domain.
- Added opt-in trusted domain plugin discovery through `reasontree.domains` Python entry points; built-in domains cannot be shadowed.
- Extended offline dataset conversion and provenance manifests for GSM8K, MATH, LogiQA, original LogiQA text records, and HumanEval; source and derived artifact hashes are recorded without bundling third-party datasets.
- Added paired multi-strategy research runs for BFS, DFS, beam search, and MCTS with shared budget ceilings, randomized condition order, repeated seeds, per-problem paired analysis, bootstrap confidence intervals, sign-flip permutation tests, and Holm–Bonferroni correction.
- Added policy ablations, provider-reported input/output token coverage, latency distributions, failure/retry accounting, and hardware/software metadata to research reports.
- Added dataset provenance ingestion to research reports and corrected version reporting to prefer the imported package version over unrelated installed metadata.
- Added publication protocol, dataset rights guidance, Phase 3 verifier and sandbox documentation, CLI integration tests, and release reproducibility guidance.
- Research reports now hash exact system prompts, record verified dataset-manifest hashes, and lock rollout depth/candidate counts, retry limits/backoff, and stop-on-solution behavior across policy ablations.
- Hardened sandbox lifecycle cleanup: timed-out or failed Docker clients trigger best-effort daemon-side container kill/removal using a validated container ID; execution images are never pulled implicitly (`--pull=never`).
- Corrected direct-baseline provider-attempt accounting across failover chains and distinguish verifier execution errors from provider request failures.
- Research sidecars now include a SHA-256 of the manifest itself and explicit derived-artifact verification status. Benchmark JSONL rejects non-finite JSON constants before model initialization.
- Expanded the complete regression suite to 190 passing tests; one live Docker integration test is skipped when the Docker runtime and required local image are unavailable.


## 0.4.0 — Phase 2 model ecosystem

- Added native OpenAI Responses API, Anthropic Messages, Gemini Interactions and GenerateContent compatibility, Hugging Face Inference Providers, Ollama, OpenAI-compatible, local Transformers, and trusted custom Python adapters.
- Added provider capability/model-catalog inspection and hardware diagnostics without returning API credentials. Unknown capabilities remain explicitly unknown rather than being inferred.
- Added a provider-neutral structured-output contract with explicit `auto`, `schema`, `json`, and `prompt` modes; automatic downgrade occurs only after a recognized format rejection.
- Added bounded transient retries with Retry-After support and explicit, operator-configured provider failover. Failover uses only providers configured by the operator.
- Added standard vendor environment-key aliases, local `.env` loading with shell-environment precedence, HTTPS requirements for keyed remote endpoints, and credential references for fallback chains.
- Added local Transformers RAM/VRAM inspection, weight-size estimates, dtype controls, 4-bit/8-bit options, memory headroom, and optional disk offload. Actual fit remains model/runtime/context dependent.
- Added the native Responses API to the local provider catalog and synchronized the packaged browser workbench.
- Added Phase 2 provider, capability, environment, retry, memory-planning, adapter-concurrency, and API regression coverage.

## 0.3.0 — Phase 1 reasoning-engine completion

- Added configurable value estimation: task evaluator, provider score, weighted hybrid, and max utility.
- Added MCTS mean, max, and discounted-mean backup policies; configurable best, seeded-sample, and softmax rollout policies.
- Added feature-based MMR and novelty-first candidate ranking over lexical and state-structural diversity features.
- Added thread-safe cooperative cancellation, with in-flight support for custom cancellable providers and Transformers generation.
- Added atomic checkpointing and compatibility-checked resume for BFS, DFS, beam, and MCTS frontier/iteration state.
- Added transient provider retries with bounded exponential backoff and retry accounting.
- Added local background run, status, cancellation, and resume API endpoints; connected the browser workbench cancellation and resume controls.
- Added CLI controls for value estimation, backup policy, candidate ranking, retry policy, checkpointing, and resume.
- Expanded Phase 1 regression tests for value policies, MCTS backup, retry/recovery, cancellation, checkpoint resume, and API background jobs.

## 0.2.0 — Search controls and verified domain expansion

- Added DFS with explicit stack-based backtracking and bounded backtrack metrics.
- Upgraded MCTS with bounded provider-guided rollouts, rollout policies, task-owned value evaluation, rollout instrumentation, and retained terminal witness paths under the shared node budget.
- Added provider-call budgets, adaptive candidate pruning, action-diversity ranking, and preservation of terminal candidates during pruning.
- Added task-level canonical-state and state-evaluation hooks for deduplication and heuristic scoring.
- Added verified Numbrix and Sudoku task domains, including partial path feasibility and Sudoku clue/uniqueness checks.
- Added exact-rational arithmetic expressions, polynomial identity checking, exact linear-system verification, and exhaustive propositional entailment checking.
- Added a restricted Python AST interpreter for deterministic code-exercise verification, with bounded fixtures, aggregate execution steps, sequence expansion, and output sizes; arbitrary Python execution is intentionally unsupported.
- Added evidence-linked scientific claim records with numeric calculation checks; source authenticity and scientific truth are explicitly outside the verifier's guarantee.
- Added a shared structured-domain task factory, `/api/domains`, `/api/solve-domain`, and the `solve-domain` CLI command.
- Updated the local workbench, documentation, examples, CI-facing source layout, and domain regression coverage.

## 0.1.0 — Initial source release

- Provider-neutral structured candidate contract.
- BFS, beam search, and UCB-based MCTS with bounded depth, node and runtime budgets.
- Native Ollama and OpenAI-compatible adapters plus a trusted Python module extension point.
- Optional local FastAPI browser workbench.
- Exact-rational Game-of-24 transition and goal verification.
- Explicit JSON run artifact saving and paired benchmark runner.
- Unit tests and offline example.
