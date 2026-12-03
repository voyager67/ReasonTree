from reasontree.engine import ReasoningEngine
from reasontree.models import Candidate, ProviderResponse, SearchConfig
from reasontree.tasks.base import ReasoningTask


class BranchingProvider:
    name = "test-provider"
    model_name = "fixture"

    def propose(self, task, node, *, limit, temperature, seed):
        if node.depth == 0:
            candidates = [
                Candidate({"step": "weak", "answer": None}, "weak branch", "low promise", 0.2),
                Candidate({"step": "strong", "answer": None}, "strong branch", "high promise", 0.9),
            ]
        elif node.state["step"] == "strong":
            candidates = [
                Candidate({"step": "complete", "answer": 42}, "finish", "answer is ready", 1.0, True)
            ]
        else:
            candidates = []
        return ProviderResponse(candidates[:limit], output_tokens=11)


def make_task():
    return ReasoningTask.from_question("Find the answer to the test problem.")


def test_beam_search_finds_model_reported_terminal_node():
    config = SearchConfig(strategy="beam", max_depth=3, max_nodes=20, branching_factor=3, beam_width=2)
    result = ReasoningEngine(BranchingProvider(), config=config).solve(make_task())
    assert result.found_solution
    assert result.verification == "model_reported"
    assert result.solution_path[-1]["state"]["answer"] == 42
    assert result.metrics.provider_calls >= 2
    assert result.metrics.output_tokens == result.metrics.provider_calls * 11


def test_bfs_expands_in_depth_order_and_exposes_parent_links():
    config = SearchConfig(strategy="bfs", max_depth=3, max_nodes=20, branching_factor=3)
    result = ReasoningEngine(BranchingProvider(), config=config).solve(make_task())
    by_id = {node["id"]: node for node in result.nodes}
    assert result.found_solution
    assert by_id[result.best_node_id]["parent_id"] in by_id
    assert by_id[result.best_node_id]["depth"] == 2


def test_mcts_respects_node_budget():
    config = SearchConfig(strategy="mcts", max_depth=10, max_nodes=1, mcts_iterations=100)
    result = ReasoningEngine(BranchingProvider(), config=config).solve(make_task())
    assert result.metrics.generated_nodes <= 1
    assert result.status == "budget_exhausted"


def test_deterministic_verification_takes_precedence_over_model_claim():
    from reasontree.tasks.game24 import Game24Task

    # One-operation branch is not a terminal state even if the model-like provider claims it is.
    class LyingProvider:
        name = "lying"
        model_name = "fixture"

        def propose(self, task, node, *, limit, temperature, seed):
            state = task.initial_state
            candidate = {
                "remaining": state["remaining"][2:] + [{
                    "id": f"n{state['next_id']}", "value": "16", "expression": "(2 * 8)",
                    "operation": {"left_id": "n0", "operator": "*", "right_id": "n1"},
                }],
                "next_id": state["next_id"] + 1,
            }
            return ProviderResponse([Candidate(candidate, "claim solution", "partial state", 1.0, True)])

    task = Game24Task.create((2, 8, 8, 14))
    result = ReasoningEngine(LyingProvider(), config=SearchConfig(max_depth=1, max_nodes=2, branching_factor=1)).solve(task)
    assert not result.found_solution
    assert result.verification == "not_found"
    assert result.metrics.rejected_candidates == 0
    assert result.nodes[-1]["state"]["remaining"][-1]["value"] == "16"


def test_non_json_candidate_is_rejected_without_crashing_search():
    class InvalidStateProvider:
        name = "invalid-state"
        model_name = "fixture"

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([
                Candidate({"bad": {1, 2, 3}}, "invalid", "not JSON serializable", 0.5)
            ])

    result = ReasoningEngine(
        InvalidStateProvider(),
        config=SearchConfig(strategy="bfs", max_depth=1, max_nodes=2, branching_factor=1),
    ).solve(make_task())
    assert result.status == "search_exhausted"
    assert result.metrics.rejected_candidates == 1
    assert result.metrics.generated_nodes == 0


def test_task_rejects_non_json_initial_state():
    try:
        ReasoningTask(
            name="bad", objective="bad", success_criteria="bad",
            initial_state={"unsupported": {1, 2}},
        )
    except ValueError as exc:
        assert "JSON-serializable" in str(exc)
    else:
        raise AssertionError("non-JSON task state was accepted")


def test_provider_failure_is_counted_as_an_attempted_call():
    class FailingProvider:
        name = "failing"
        model_name = "fixture"

        def propose(self, task, node, *, limit, temperature, seed):
            raise RuntimeError("provider unavailable")

    result = ReasoningEngine(
        FailingProvider(),
        config=SearchConfig(strategy="bfs", max_depth=1, max_nodes=2, branching_factor=1),
    ).solve(make_task())
    assert result.status == "error"
    assert result.metrics.provider_calls == 1
    assert "provider unavailable" in result.stop_reason


def test_dfs_backtracks_from_dead_end_and_finds_alternative_branch():
    class BacktrackingProvider:
        name = "backtracking-provider"
        model_name = "fixture"

        def propose(self, task, node, *, limit, temperature, seed):
            if node.depth == 0:
                candidates = [
                    Candidate({"branch": "dead"}, "dead end", "high initial score", 0.95),
                    Candidate({"branch": "live"}, "live alternative", "lower initial score", 0.75),
                ]
            elif node.state.get("branch") == "live":
                candidates = [Candidate({"branch": "solved", "answer": 9}, "finish", "answer", 1.0, True)]
            else:
                candidates = []
            return ProviderResponse(candidates[:limit])

    result = ReasoningEngine(
        BacktrackingProvider(),
        config=SearchConfig(strategy="dfs", max_depth=4, max_nodes=10, branching_factor=2),
    ).solve(make_task())
    assert result.found_solution
    assert result.strategy == "dfs"
    assert result.metrics.backtracks >= 1
    assert result.solution_path[-1]["state"]["answer"] == 9


def test_mcts_uses_bounded_rollouts_and_reports_rollout_metrics():
    result = ReasoningEngine(
        BranchingProvider(),
        config=SearchConfig(
            strategy="mcts", max_depth=4, max_nodes=20, branching_factor=2,
            mcts_iterations=8, mcts_rollout_depth=2, mcts_rollout_candidates=2,
            max_provider_calls=20,
        ),
    ).solve(make_task())
    assert result.metrics.rollout_calls > 0
    assert result.metrics.rollout_steps > 0
    assert result.metrics.provider_calls <= 20
    assert result.metrics.value_evaluations >= 1


def test_provider_call_budget_stops_search_cleanly():
    result = ReasoningEngine(
        BranchingProvider(),
        config=SearchConfig(strategy="beam", max_depth=4, max_nodes=20, max_provider_calls=1),
    ).solve(make_task())
    assert result.status == "budget_exhausted"
    assert result.metrics.provider_calls == 1


def test_adaptive_pruning_is_measured_and_can_be_disabled():
    class WideProvider:
        name = "wide"
        model_name = "fixture"

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([
                Candidate({"value": 1}, "top option", "top", 0.9),
                Candidate({"value": 2}, "weak option", "weak", 0.1),
            ][:limit])

    pruned = ReasoningEngine(
        WideProvider(), config=SearchConfig(strategy="bfs", max_depth=1, max_nodes=5, branching_factor=2, pruning_delta=0.1),
    ).solve(make_task())
    assert pruned.metrics.pruned_candidates == 1
    unpruned = ReasoningEngine(
        WideProvider(), config=SearchConfig(strategy="bfs", max_depth=1, max_nodes=5, branching_factor=2, adaptive_pruning=False),
    ).solve(make_task())
    assert unpruned.metrics.pruned_candidates == 0
    assert unpruned.metrics.generated_nodes == 2


def test_adaptive_pruning_never_discards_terminal_model_claim():
    class TerminalCandidateProvider:
        name = "terminal-preservation"
        model_name = "fixture"

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([
                Candidate({"branch": "ordinary"}, "ordinary", "high heuristic", 0.99),
                Candidate({"branch": "terminal", "answer": 24}, "verified-like finish", "terminal proposal", 0.05, True),
            ][:limit])

    result = ReasoningEngine(
        TerminalCandidateProvider(),
        config=SearchConfig(strategy="beam", max_depth=1, max_nodes=5, branching_factor=2, pruning_delta=0.01),
    ).solve(make_task())
    assert result.found_solution
    assert result.verification == "model_reported"
    assert any(node["terminal"] for node in result.nodes)
    assert result.metrics.pruned_candidates == 0


def test_duplicate_candidates_inside_one_provider_batch_are_deduplicated():
    class DuplicateProvider:
        name = "duplicate"
        model_name = "fixture"

        def propose(self, task, node, *, limit, temperature, seed):
            duplicate = Candidate({"same": "state"}, "same state", "duplicate branch", 0.8)
            return ProviderResponse([duplicate, duplicate][:limit])

    result = ReasoningEngine(
        DuplicateProvider(),
        config=SearchConfig(strategy="bfs", max_depth=1, max_nodes=5, branching_factor=2, adaptive_pruning=False),
    ).solve(make_task())
    assert result.metrics.generated_nodes == 1
    assert result.metrics.duplicate_candidates == 1


def test_mcts_materializes_verified_rollout_witness_into_solution_path():
    class IncrementVerifier:
        def validate_transition(self, previous, candidate):
            return (candidate.get("step") == previous.get("step") + 1, "step must increment by one")

        def is_goal(self, state):
            solved = state.get("step") == 2
            return solved, "step reached two" if solved else "not complete"

        def evaluate_state(self, state):
            return min(1.0, state.get("step", 0) / 2)

    class RolloutFinisher:
        name = "rollout-finisher"
        model_name = "fixture"

        def propose(self, task, node, *, limit, temperature, seed):
            if node.id == "n0":
                return ProviderResponse([Candidate({"step": 1}, "first step", "one", 0.5)])
            if node.id.startswith("rollout"):
                return ProviderResponse([Candidate({"step": 2}, "second step", "goal", 0.5)])
            return ProviderResponse([])

    task = ReasoningTask(
        name="increment", objective="Increment twice", initial_state={"step": 0},
        success_criteria="Reach step two", verifier=IncrementVerifier(),
    )
    result = ReasoningEngine(
        RolloutFinisher(),
        config=SearchConfig(
            strategy="mcts", max_depth=3, max_nodes=5, branching_factor=1,
            mcts_iterations=1, mcts_rollout_depth=2, mcts_rollout_candidates=1,
        ),
    ).solve(task)
    assert result.found_solution
    assert result.verification == "verified"
    assert [item["state"]["step"] for item in result.solution_path] == [0, 1, 2]
    assert result.metrics.generated_nodes == 2
    assert result.nodes[-1]["verified"] is True


def test_search_config_rejects_boolean_or_non_numeric_controls():
    import pytest

    with pytest.raises(TypeError, match="temperature must be a number"):
        SearchConfig(temperature=True)
    with pytest.raises(TypeError, match="max_runtime_seconds must be a number"):
        SearchConfig(max_runtime_seconds="10")


def test_failover_provider_attempts_are_charged_to_search_call_budget():
    from reasontree.providers.base import ProviderRequestError
    from reasontree.providers.fallback import FailoverProvider

    class Primary:
        name = "primary"
        model_name = "primary-model"

        def propose(self, task, node, *, limit, temperature, seed):
            raise ProviderRequestError("temporary outage", provider=self.name, status_code=503, retryable=True)

    class Backup:
        name = "backup"
        model_name = "backup-model"

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([Candidate({**node.state, "answer": "backup"}, "finish", "fallback", 0.9, True)])

    single_budget = ReasoningEngine(
        FailoverProvider([Primary(), Backup()]),
        config=SearchConfig(strategy="bfs", max_depth=1, max_nodes=3, max_provider_calls=1, provider_max_retries=0),
    ).solve(make_task())
    assert single_budget.metrics.provider_calls == 1
    assert not single_budget.found_solution

    two_call_budget = ReasoningEngine(
        FailoverProvider([Primary(), Backup()]),
        config=SearchConfig(strategy="bfs", max_depth=1, max_nodes=3, max_provider_calls=2, provider_max_retries=0),
    ).solve(make_task())
    assert two_call_budget.metrics.provider_calls == 2
    assert two_call_budget.found_solution


def test_provider_retry_honors_server_retry_after(monkeypatch):
    from reasontree.cancellation import CancellationToken
    from reasontree.providers.base import ProviderRequestError

    class RetryOnce:
        name = "retry-after-fixture"
        model_name = "retry-after-model"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed):
            self.calls += 1
            if self.calls == 1:
                raise ProviderRequestError(
                    "rate limited", provider=self.name, status_code=429,
                    retryable=True, retry_after_seconds=0.037,
                )
            return ProviderResponse([Candidate(
                {**node.state, "answer": "retry-after"}, "finish", "after server delay", 0.9, True
            )])

    observed_delays = []
    monkeypatch.setattr(
        CancellationToken, "wait",
        lambda self, delay: observed_delays.append(delay) or False,
    )
    provider = RetryOnce()
    result = ReasoningEngine(
        provider,
        config=SearchConfig(
            strategy="bfs", max_depth=1, max_nodes=3, branching_factor=1,
            provider_max_retries=1, provider_retry_backoff_seconds=0.001,
        ),
    ).solve(make_task())
    assert result.found_solution
    assert observed_delays == [0.037]
