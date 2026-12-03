from __future__ import annotations

import json

import pytest

from reasontree.cancellation import CancellationToken
from reasontree.engine import CheckpointError, ReasoningEngine
from reasontree.models import Candidate, ProviderResponse, SearchConfig, SearchNode
from reasontree.tasks.base import ReasoningTask


class OneStepProvider:
    name = "phase1-fixture"
    model_name = "phase1-model"

    def propose(self, task, node, *, limit, temperature, seed):
        return ProviderResponse([
            Candidate({**node.state, "answer": 7}, "complete", "fixture result", 0.5, True)
        ][:limit])


def test_value_estimators_select_task_provider_hybrid_and_max_policies():
    class Evaluator:
        def validate_transition(self, previous, candidate):
            return True, "valid"

        def is_goal(self, state):
            return False, "not terminal"

        def evaluate_state(self, state):
            return float(state["task_value"])

    class ScoredProvider:
        name = "value-fixture"
        model_name = "value-model"

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([Candidate({"task_value": 0.8}, "candidate", "scored", 0.1)])

    task = ReasoningTask(
        name="value test", objective="compare policies", initial_state={"task_value": 0.5},
        success_criteria="never true", verifier=Evaluator(),
    )
    expected = {"provider": 0.1, "task": 0.8, "hybrid": 0.59, "max": 0.8}
    for policy, score in expected.items():
        result = ReasoningEngine(
            ScoredProvider(), config=SearchConfig(
                strategy="bfs", max_depth=1, max_nodes=3, branching_factor=1,
                adaptive_pruning=False, value_estimator=policy,
            ),
        ).solve(task)
        assert result.nodes[-1]["score"] == pytest.approx(score)


def test_mcts_backup_policy_changes_exploitation_estimator():
    def select(policy):
        engine = ReasoningEngine(OneStepProvider(), config=SearchConfig(
            strategy="mcts", exploration_constant=0, backup_policy=policy,
        ))
        root = SearchNode("n0", {}, None, "root", "root", 0, 0.5, visits=10)
        a = SearchNode("n1", {}, "n0", "a", "a", 1, 0.5, visits=2, value_sum=1.8, value_max=0.95)
        b = SearchNode("n2", {}, "n0", "b", "b", 1, 0.5, visits=2, value_sum=1.6, value_max=1.0)
        root.children = ["n1", "n2"]
        engine.nodes = {"n0": root, "n1": a, "n2": b}
        return engine._select_ucb_child(root).id

    assert select("mean") == "n1"
    assert select("max") == "n2"


def test_transient_provider_failures_retry_and_recover():
    class IntermittentProvider:
        name = "intermittent"
        model_name = "recoverable"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed):
            self.calls += 1
            if self.calls < 3:
                raise TimeoutError("provider timed out")
            return ProviderResponse([Candidate({"answer": 7}, "complete", "done", 0.9, True)])

    provider = IntermittentProvider()
    result = ReasoningEngine(provider, config=SearchConfig(
        strategy="bfs", max_depth=2, max_nodes=4, branching_factor=1,
        provider_max_retries=2, provider_retry_backoff_seconds=0,
    )).solve(ReasoningTask.from_question("Return a small answer."))
    assert result.status == "solution_found"
    assert result.metrics.provider_calls == 3
    assert result.metrics.provider_retries == 2
    assert result.metrics.provider_failures == 0


def test_non_retryable_provider_failure_is_not_retried():
    class InvalidProvider:
        name = "invalid"
        model_name = "invalid"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed):
            self.calls += 1
            raise RuntimeError("invalid response schema")

    provider = InvalidProvider()
    result = ReasoningEngine(provider, config=SearchConfig(
        strategy="bfs", max_depth=1, provider_max_retries=3, provider_retry_backoff_seconds=0,
    )).solve(ReasoningTask.from_question("Return a small answer."))
    assert result.status == "error"
    assert provider.calls == 1
    assert result.metrics.provider_failures == 1


def test_cancellation_is_reported_and_checkpoint_can_resume(tmp_path):
    token = CancellationToken()

    class CancelOnceProvider:
        name = "cancel-once"
        model_name = "stable"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed, cancellation_token=None):
            self.calls += 1
            if self.calls == 1:
                cancellation_token.cancel("test cancellation")
                return ProviderResponse([Candidate({"answer": 7}, "complete", "done", 0.9, True)])
            return ProviderResponse([Candidate({"answer": 7}, "complete", "done", 0.9, True)])

    provider = CancelOnceProvider()
    checkpoint = tmp_path / "search-checkpoint.json"
    config = SearchConfig(strategy="bfs", max_depth=2, max_nodes=5, branching_factor=1)
    task = ReasoningTask.from_question("Return a small answer.")
    cancelled = ReasoningEngine(provider, config=config, checkpoint_path=checkpoint).solve(
        task, cancellation_token=token,
    )
    assert cancelled.status == "cancelled"
    assert checkpoint.exists()
    payload = json.loads(checkpoint.read_text())
    assert payload["search_state"]["frontier"] == ["n0"]

    resumed = ReasoningEngine(provider, config=config, checkpoint_path=checkpoint).solve(
        task, resume_from=checkpoint,
    )
    assert resumed.status == "solution_found"
    assert resumed.metrics.resumed_from_checkpoint is True
    assert resumed.metrics.provider_calls == 2


def test_checkpoint_rejects_different_task_and_allows_increased_budgets(tmp_path):
    checkpoint = tmp_path / "saved.json"
    task = ReasoningTask.from_question("Find a number.")
    config = SearchConfig(strategy="bfs", max_depth=2, max_nodes=3, branching_factor=1)
    ReasoningEngine(OneStepProvider(), config=config, checkpoint_path=checkpoint).solve(task)

    with pytest.raises(CheckpointError, match="different task"):
        ReasoningEngine(OneStepProvider(), config=config).solve(
            ReasoningTask.from_question("Find a different number."), resume_from=checkpoint,
        )

    larger = SearchConfig(strategy="bfs", max_depth=3, max_nodes=10, branching_factor=1)
    resumed = ReasoningEngine(OneStepProvider(), config=larger).solve(task, resume_from=checkpoint)
    assert resumed.metrics.resumed_from_checkpoint


def test_checkpoint_resume_rejects_reduced_resource_budgets(tmp_path):
    checkpoint = tmp_path / "saved.json"
    task = ReasoningTask.from_question("Find a number.")
    original = SearchConfig(strategy="bfs", max_depth=2, max_nodes=8, branching_factor=1)
    ReasoningEngine(OneStepProvider(), config=original, checkpoint_path=checkpoint).solve(task)
    reduced = SearchConfig(strategy="bfs", max_depth=2, max_nodes=2, branching_factor=1)
    with pytest.raises(CheckpointError, match="max_nodes"):
        ReasoningEngine(OneStepProvider(), config=reduced).solve(task, resume_from=checkpoint)


def test_softmax_rollout_and_novelty_ranking_are_configurable():
    config = SearchConfig(
        strategy="mcts", rollout_policy="softmax", candidate_ranking="novelty",
        diversity_mode="structural", backup_policy="discounted_mean",
    )
    assert config.rollout_policy == "softmax"
    assert config.candidate_ranking == "novelty"
    assert config.diversity_mode == "structural"
    assert config.backup_policy == "discounted_mean"


def test_structural_diversity_uses_state_content_not_only_action_words():
    engine = ReasoningEngine(OneStepProvider(), config=SearchConfig(
        strategy="beam", candidate_ranking="mmr", diversity_mode="combined", diversity_weight=0.9,
    ))
    left = Candidate({"choice": "north"}, "select option", "select option", 0.9)
    right = Candidate({"choice": "south"}, "select option", "select option", 0.8)
    left_features = engine._candidate_features(left, left.state)
    right_features = engine._candidate_features(right, right.state)
    assert engine._jaccard(left_features, right_features) < 1.0


def test_cancellation_token_can_be_requested_before_search():
    token = CancellationToken()
    token.cancel("caller stopped before start")
    result = ReasoningEngine(OneStepProvider()).solve(
        ReasoningTask.from_question("Return a small answer."), cancellation_token=token,
    )
    assert result.status == "cancelled"
    assert result.metrics.provider_calls == 0


def test_mcts_can_continue_after_first_solution_when_requested():
    class CountingProvider:
        name = "counting"
        model_name = "fixture"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed):
            self.calls += 1
            if node.depth == 0:
                return ProviderResponse([Candidate({"answer": 1}, "first", "one", 0.8, True)])
            return ProviderResponse([])

    provider = CountingProvider()
    result = ReasoningEngine(provider, config=SearchConfig(
        strategy="mcts", max_depth=2, max_nodes=5, branching_factor=1,
        mcts_iterations=3, stop_on_first_solution=False,
    )).solve(ReasoningTask.from_question("Return one."))
    assert result.found_solution
    assert result.metrics.provider_calls >= 1
    assert result.metrics.provider_calls <= 3


def test_http_server_errors_are_retried_but_permission_errors_are_not():
    from urllib.error import HTTPError

    class HttpRetryProvider:
        name = "http-retry"
        model_name = "status-codes"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed):
            self.calls += 1
            if self.calls == 1:
                raise HTTPError("https://provider.invalid", 503, "Server Error", None, None)
            return ProviderResponse([
                Candidate({"answer": "recovered"}, "complete", "server recovered", 0.8, True)
            ][:limit])

    provider = HttpRetryProvider()
    result = ReasoningEngine(provider, config=SearchConfig(
        strategy="bfs", max_depth=2, max_nodes=3, branching_factor=1,
        provider_max_retries=1, provider_retry_backoff_seconds=0,
    )).solve(ReasoningTask.from_question("Recover after a transient HTTP failure."))
    assert result.status == "solution_found"
    assert provider.calls == 2
    assert result.metrics.provider_retries == 1

    class PermissionFailureProvider:
        name = "permission-error"
        model_name = "not-transient"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed):
            self.calls += 1
            raise PermissionError("local file permission denied")

    provider = PermissionFailureProvider()
    result = ReasoningEngine(provider, config=SearchConfig(
        strategy="bfs", max_depth=1, provider_max_retries=3, provider_retry_backoff_seconds=0,
    )).solve(ReasoningTask.from_question("Do not retry a permanent permission failure."))
    assert result.status == "error"
    assert provider.calls == 1
    assert result.metrics.provider_retries == 0


@pytest.mark.parametrize("strategy", ["bfs", "dfs", "beam", "mcts"])
def test_checkpoint_resume_restores_each_search_strategy(strategy, tmp_path):
    token = CancellationToken()

    class CancelThenSolveProvider:
        name = "resume-all-strategies"
        model_name = "fixture-model"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed, cancellation_token=None):
            self.calls += 1
            if self.calls == 1:
                cancellation_token.cancel("pause after first provider operation")
            return ProviderResponse([
                Candidate({"answer": 42}, "return 42", "deterministic fixture answer", 0.9, True)
            ][:limit])

    provider = CancelThenSolveProvider()
    checkpoint = tmp_path / f"{strategy}.checkpoint.json"
    config = SearchConfig(
        strategy=strategy, max_depth=3, max_nodes=8, branching_factor=1,
        beam_width=2, mcts_iterations=4, mcts_rollout_depth=1,
        mcts_rollout_candidates=1, max_provider_calls=12,
        checkpoint_interval=1, adaptive_pruning=False,
    )
    task = ReasoningTask.from_question(f"Resume the interrupted {strategy} search.")
    interrupted = ReasoningEngine(
        provider, config=config, checkpoint_path=checkpoint,
    ).solve(task, cancellation_token=token)
    assert interrupted.status == "cancelled"
    assert checkpoint.is_file()

    resumed = ReasoningEngine(
        provider, config=config, checkpoint_path=checkpoint,
    ).solve(task, resume_from=checkpoint)
    assert resumed.status == "solution_found"
    assert resumed.verification == "model_reported"
    assert resumed.metrics.resumed_from_checkpoint is True
    assert resumed.solution_path[-1]["state"]["answer"] == 42
