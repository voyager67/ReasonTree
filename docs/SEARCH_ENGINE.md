# Search engine design

## State and task contract

A `ReasoningTask` provides a JSON-compatible initial state, an objective, success criteria and an optional deterministic verifier. Providers propose complete successor states. The engine validates JSON and transitions before accepting them. A verifier may provide `canonicalize_state(state)` for transposition-table deduplication and `evaluate_state(state)` for a domain heuristic.

## Search strategies

### BFS and DFS/backtracking

BFS explores a FIFO frontier in depth order. DFS uses a LIFO stack, follows the best-ranked alternative first, and returns to retained siblings when it reaches a dead end or depth limit. Both enforce node, provider-call, depth, runtime and (for DFS) backtrack budgets.

### Beam search and candidate ranking

Beam search ranks each frontier layer using one of three policies: score-only, novelty-first, or maximal marginal relevance (MMR). Diversity features can be lexical (action/summary language), structural (state paths and primitive values), or combined. The feature-based approach is deterministic and dependency-free; it is not semantic embedding similarity. Adaptive pruning is heuristic and can discard a path that would later solve an arbitrary task, so terminal states are always retained.

### MCTS: rollout, values and backup

MCTS uses UCB tree selection, expansion, bounded playouts and configurable backpropagation. Rollout policies are `best`, seeded `sample`, and `softmax` over estimated state utilities. Value estimators are `provider`, `task`, weighted `hybrid`, and `max`; task evaluation is used only when the verifier implements `evaluate_state`. Backup policies are `mean`, `max`, and `discounted_mean`, with `discount_gamma` controlling the latter.

The values are search utilities, not calibrated probabilities. Model scores and task heuristics can be misspecified. This implementation is a language-model-guided search framework, not classical MCTS over a complete deterministic simulator.

## Cancellation and provider recovery

`CancellationToken` is thread-safe. The engine checks it between search operations and before/after provider operations. Custom providers can support prompt in-flight stopping by accepting a `cancellation_token` keyword. Transformers generation uses a stopping criterion. The bundled urllib-based HTTP adapters can only observe cancellation before/after a request; an in-flight request ends when the endpoint responds or its provider timeout is reached.

Recognized transient connection/timeout/rate-limit/server errors are retried with bounded exponential backoff. Each attempt counts toward `max_provider_calls`. Non-transient errors are surfaced immediately. Retry exhaustion is recorded and the current search checkpoint is preserved when checkpointing is enabled.

## Checkpoint and resume

Pass `checkpoint_path` to `ReasoningEngine` or use CLI `--checkpoint`. The engine writes atomic JSON checkpoints periodically and always on cancellation, budget completion, errors, and normal finish. A checkpoint contains task/provider identity, search-policy configuration, nodes, visited-state keys, metrics, and algorithm frontier/iteration state.

Resume with `solve(task, resume_from=path)` or CLI `--resume-from`. Task, verifier type, provider name/model, and semantic search policies must match. Resource limits may be increased (depth, nodes, provider calls, backtracks, or MCTS iterations), but not reduced below the checkpoint's recorded limits. Runtime allowance applies to the resumed process, while accumulated duration remains in metrics. Checkpoints are local task data and should be protected accordingly.

The API provides `POST /api/runs`, `GET /api/runs/{id}`, `POST /api/runs/{id}/cancel`, and `POST /api/runs/{id}/resume` for loopback-managed background searches. API run records live in memory; checkpoint files remain on disk.

## Budget accounting

- `max_nodes` counts accepted non-root nodes, including materialized rollout witnesses.
- `max_provider_calls` includes expansion and rollout calls and retry attempts.
- `max_runtime_seconds` is checked between synchronous operations; it cannot preempt arbitrary custom code that ignores cancellation.
- `max_depth` bounds tree and rollout transition depth.
- `max_backtracks` bounds DFS dead-end/depth-cutoff recoveries.
- `mcts_iterations`, `mcts_rollout_depth`, and `mcts_rollout_candidates` bound MCTS work.
- `checkpoint_interval` controls periodic disk writes; cancellation and finalization force a write.

## Verification outcomes

`verified` means a deterministic task verifier accepted the transition sequence and terminal goal. `model_reported` means a provider marked a candidate as a solution but no deterministic terminal verifier is available. `not_found` means no terminal node was found within the configured search. None is a general guarantee of natural-language semantic correctness.

## Verifier extension hooks

```python
class MyVerifier:
    def validate_transition(self, previous_state, next_state) -> tuple[bool, str]: ...
    def is_goal(self, state) -> tuple[bool, str]: ...
    def evaluate_state(self, state) -> float: ...  # optional, normalized utility in [0, 1]
    def canonicalize_state(self, state) -> dict: ...  # optional
```

A canonicalizer must preserve all task-relevant distinctions. A heuristic should be stable and explainable; it must not be presented as a probability unless calibrated and validated separately.
