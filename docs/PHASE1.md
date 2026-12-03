# Phase 1 — Reasoning engine implementation audit

**Release:** 0.3.0  
**Status:** Implemented for the documented local-first execution model.

This audit maps the Phase 1 requirements to concrete implementation points and regression coverage. “Implemented” describes software behavior covered by the repository, not a guarantee that search will find an optimal answer for arbitrary natural-language tasks.

## Requirement mapping

| Requirement | Implementation | Verification |
|---|---|---|
| Configurable MCTS rollouts | `SearchConfig.rollout_policy`: `best`, seeded `sample`, `softmax`; configurable rollout depth and candidate count | `tests/test_engine.py`, `tests/test_phase1_completeness.py` |
| Configurable value estimation | `task`, `provider`, weighted `hybrid`, `max`; task estimators are optional verifier hooks | `test_value_estimators_select_task_provider_hybrid_and_max_policies` |
| Configurable MCTS backup | `mean`, `max`, `discounted_mean` with `discount_gamma` | `test_mcts_backup_policy_changes_exploitation_estimator` |
| Adaptive beam ranking | Score-only, MMR and novelty-first selection; adaptive score pruning | `tests/test_engine.py`, `test_softmax_rollout_and_novelty_ranking_are_configurable` |
| Candidate diversity | Lexical, structural or combined state/action features | `test_structural_diversity_uses_state_content_not_only_action_words` |
| Duplicate-state handling | Task-defined canonicalization and a global transposition/deduplication set | `tests/test_engine.py`, duplicate-candidate assertions |
| Cooperative cancellation | Thread-safe token, Python API, CLI SIGINT, managed local API and browser Cancel action | `test_cancellation_is_reported_and_checkpoint_can_resume`, API cancellation/resume integration test |
| In-flight provider cancellation | Optional provider token extension; Transformers stopping criteria | Provider tests; HTTP adapter behavior is bounded by its request timeout |
| Recovery from transient failures | Bounded exponential retry for recognized timeout/connection/HTTP 429/5xx errors; retry attempts count toward provider budget | `test_transient_provider_failures_retry_and_recover`, `test_http_server_errors_are_retried_but_permission_errors_are_not` |
| Checkpoint and resume | Atomic JSON snapshots with task/provider/semantic-config checks; BFS, DFS, beam frontier and MCTS iteration recovery | `test_checkpoint_resume_restores_each_search_strategy` |
| Budget enforcement | Node, depth, provider-call, runtime, DFS backtrack, MCTS iteration/rollout and checkpoint controls | `tests/test_engine.py`, `tests/test_phase1_completeness.py` |

## User-facing controls

The CLI exposes the Phase 1 controls through `reasontree solve --help` and `reasontree demo --help`. The Python entry point accepts `CancellationToken` and `resume_from`. Managed API runs expose:

- `POST /api/runs` and `POST /api/runs/domain`
- `GET /api/runs/{run_id}`
- `POST /api/runs/{run_id}/cancel`
- `POST /api/runs/{run_id}/resume`

The browser workbench exposes the search policies, search budgets, cancellation and resume controls. The local API run registry is intentionally in-memory and single-user; checkpoint files are the durable local recovery artifact.

## Semantics and boundaries

- Search scores are utilities for ranking and selection, not calibrated probabilities.
- A task evaluator only influences search when the task verifier provides `evaluate_state`; it does not replace the terminal verifier.
- Lexical and structural features provide deterministic diversity signals. They do not claim semantic equivalence or embedding-level diversity.
- Adaptive pruning can discard a branch that would later prove useful on an arbitrary task. Disable it when exhaustive exploration matters more than budget efficiency.
- Cancellation is cooperative. Custom providers may stop promptly by observing the token. The Transformers provider can stop generation; urllib-based HTTP adapters observe cancellation before/after the request, so an in-flight request completes or reaches its configured timeout.
- Runtime limits are checked between synchronous operations and cannot forcibly interrupt arbitrary custom provider code that ignores the cancellation contract.
- Checkpoints contain prompts and intermediate states. Keep them local and protect them as potentially sensitive data.

## Release verification

At the 0.3.0 release cut, the repository's test suite completed with **82 passing tests**. Python compilation and browser JavaScript syntax checks also passed. The Python wheel was built and installed into a clean virtual environment, and the installed CLI ran the offline MCTS demo. Ruff was not installed in the build environment, so a local Ruff lint result is not claimed; CI is configured to run it.
