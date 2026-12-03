import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from reasontree.api import app  # noqa: E402


def test_local_api_health_and_security_headers():
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"


def test_api_rejects_cross_origin_calls():
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.get("/api/health", headers={"Origin": "http://attacker.example"})
    assert response.status_code == 403


def test_api_rejects_non_loopback_host():
    client = TestClient(app, base_url="http://example.com")
    response = client.get("/api/health")
    assert response.status_code == 403


def test_api_rejects_non_loopback_root_host():
    client = TestClient(app, base_url="http://example.com")
    response = client.get("/")
    assert response.status_code == 403


def test_api_serves_packaged_browser_workbench():
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.get("/")
    assert response.status_code == 200
    assert "ReasonTree" in response.text
    assert response.headers["x-frame-options"] == "DENY"


def test_api_executes_a_local_provider_search(monkeypatch):
    from reasontree import api as api_module
    from reasontree.models import Candidate, ProviderResponse

    class FixtureProvider:
        name = "integration-fixture"
        model_name = "local-test-model"

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([
                Candidate(
                    {**node.state, "answer": "verified by test fixture"},
                    "complete task",
                    "Fixture provider completed the request.",
                    0.9,
                    True,
                )
            ][:limit])

    monkeypatch.setattr(api_module, "provider_from_env", lambda: FixtureProvider())
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.post(
        "/api/solve",
        json={
            "task": "Return a test answer.",
            "goal": "Return a concise answer.",
            "strategy": "beam",
            "max_depth": 2,
            "max_nodes": 4,
            "branching_factor": 1,
            "beam_width": 1,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "integration-fixture"
    assert payload["verification"] == "model_reported"
    assert payload["solution_path"][-1]["state"]["answer"] == "verified by test fixture"


def test_api_advertises_built_in_verified_domains():
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.get("/api/domains")
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()["domains"]}
    assert {"sudoku", "numbrix", "arithmetic", "algebraic_identity", "linear_system", "propositional_logic", "python_code", "sandboxed_python", "scientific_evidence"} <= ids


def test_domain_api_executes_a_deterministically_verified_task(monkeypatch):
    from reasontree import api as api_module
    from reasontree.models import Candidate, ProviderResponse

    class FixtureProvider:
        name = "domain-fixture"
        model_name = "local-domain-test"

        def propose(self, task, node, *, limit, temperature, seed):
            state = {**node.state, "answer": "x * y + 4"}
            return ProviderResponse([Candidate(state, "evaluate expression", "exact result", 0.9, True)])

    monkeypatch.setattr(api_module, "provider_from_env", lambda: FixtureProvider())
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.post(
        "/api/solve-domain",
        json={
            "domain": "arithmetic",
            "payload": {"problem": "Calculate target", "target": 10, "variables": {"x": 2, "y": 3}},
            "strategy": "dfs",
            "max_depth": 2,
            "max_nodes": 4,
            "branching_factor": 1,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["verification"] == "verified"
    assert payload["strategy"] == "dfs"
    assert payload["solution_path"][-1]["state"]["answer"] == "x * y + 4"


def test_domain_api_rejects_invalid_domain_payload():
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.post(
        "/api/solve-domain",
        json={"domain": "sudoku", "payload": {"grid": [[0, 0], [0, 0]]}},
    )
    assert response.status_code == 400


def test_api_search_options_forward_full_search_budgets_and_mcts_controls():
    from reasontree.api import SearchOptions, _search_config

    options = SearchOptions(
        strategy="mcts", max_nodes=250, max_provider_calls=700,
        max_runtime_seconds=45, max_backtracks=300, mcts_rollout_depth=5,
        mcts_rollout_candidates=4, rollout_policy="sample", exploration_constant=2.0,
        random_seed=17, adaptive_pruning=False, pruning_delta=0.2, diversity_weight=0.3,
    )
    config = _search_config(options)
    assert config.max_nodes == 250
    assert config.max_provider_calls == 700
    assert config.max_runtime_seconds == 45
    assert config.max_backtracks == 300
    assert config.mcts_rollout_depth == 5
    assert config.mcts_rollout_candidates == 4
    assert config.rollout_policy == "sample"
    assert config.exploration_constant == 2.0
    assert config.random_seed == 17
    assert config.adaptive_pruning is False
    assert config.pruning_delta == 0.2
    assert config.diversity_weight == 0.3


def test_async_api_run_can_be_cancelled_and_resumed(monkeypatch, tmp_path):
    import time

    from reasontree import api as api_module
    from reasontree.models import Candidate, ProviderResponse

    class CooperativeFixtureProvider:
        name = "async-fixture"
        model_name = "async-model"

        def __init__(self):
            self.calls = 0

        def propose(self, task, node, *, limit, temperature, seed, cancellation_token=None):
            self.calls += 1
            if self.calls == 1:
                cancellation_token.cancel("fixture cancellation")
                return ProviderResponse([])
            return ProviderResponse([
                Candidate({**node.state, "answer": "resumed"}, "finish", "resumed after checkpoint", 0.9, True)
            ][:limit])

    provider = CooperativeFixtureProvider()
    monkeypatch.setattr(api_module, "provider_from_env", lambda: provider)
    monkeypatch.setattr(api_module.Path, "home", lambda: tmp_path)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    started = client.post("/api/runs", json={
        "task": "Return an answer after an interruption.",
        "strategy": "bfs", "max_depth": 2, "max_nodes": 8, "branching_factor": 1,
        "provider_max_retries": 0,
    })
    assert started.status_code == 200, started.text
    run_id = started.json()["run_id"]

    status = None
    deadline = time.time() + 5
    while time.time() < deadline:
        status = client.get(f"/api/runs/{run_id}").json()
        if status["status"] == "cancelled":
            break
        time.sleep(0.02)
    assert status is not None and status["status"] == "cancelled", status
    assert status["checkpoint_path"]

    resumed = client.post(f"/api/runs/{run_id}/resume")
    assert resumed.status_code == 200, resumed.text
    resumed_id = resumed.json()["run_id"]
    resumed_status = None
    deadline = time.time() + 5
    while time.time() < deadline:
        resumed_status = client.get(f"/api/runs/{resumed_id}").json()
        if resumed_status["status"] not in {"queued", "running"}:
            break
        time.sleep(0.02)
    assert resumed_status is not None
    assert resumed_status["status"] == "solution_found", resumed_status
    assert resumed_status["result"]["metrics"]["resumed_from_checkpoint"] is True


def test_api_search_options_expose_value_policy_recovery_and_ranking():
    from reasontree.api import SearchOptions, _search_config

    options = SearchOptions(
        rollout_policy="softmax", value_estimator="task", task_value_weight=0.85,
        backup_policy="discounted_mean", discount_gamma=0.8,
        candidate_ranking="novelty", diversity_mode="structural",
        provider_max_retries=4, provider_retry_backoff_seconds=0.5,
        stop_on_first_solution=False,
    )
    config = _search_config(options)
    assert config.rollout_policy == "softmax"
    assert config.value_estimator == "task"
    assert config.task_value_weight == 0.85
    assert config.backup_policy == "discounted_mean"
    assert config.discount_gamma == 0.8
    assert config.candidate_ranking == "novelty"
    assert config.diversity_mode == "structural"
    assert config.provider_max_retries == 4
    assert config.provider_retry_backoff_seconds == 0.5
    assert config.stop_on_first_solution is False


def test_provider_catalog_includes_openai_responses_provider():
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.get("/api/providers")
    assert response.status_code == 200
    providers = {item["id"] for item in response.json()["providers"]}
    assert "openai-responses" in providers


def test_capability_diagnostics_do_not_return_provider_credentials(monkeypatch):
    from reasontree import api as api_module
    from reasontree.providers.base import ProviderCapabilities

    class ProviderFixture:
        name = "secret-fixture"
        model_name = "model-fixture"
        api_key = "must-never-appear-in-api-response"

    monkeypatch.setattr(api_module, "provider_from_env", lambda: ProviderFixture())
    monkeypatch.setattr(
        api_module,
        "inspect_provider",
        lambda provider: ProviderCapabilities(
            provider=provider.name, model=provider.model_name, protocol="fixture"
        ),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.get("/api/capabilities")
    assert response.status_code == 200, response.text
    assert "must-never-appear-in-api-response" not in response.text
    assert response.json()["provider"] == "secret-fixture"


def test_provider_catalog_includes_native_responses_and_local_options():
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.get("/api/providers")
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()["providers"]}
    assert {"openai-responses", "openai-compatible", "ollama", "anthropic", "gemini", "huggingface", "transformers", "python-module"} <= ids




def test_api_rejects_non_loopback_client_even_with_spoofed_localhost_host():
    def client_for(client_host: str) -> TestClient:
        async def wrapped(scope, receive, send):
            await app({**scope, "client": (client_host, 54321)}, receive, send)

        return TestClient(wrapped, base_url="http://localhost:8765")

    assert client_for("192.0.2.10").get("/api/health", headers={"Host": "localhost:8765"}).status_code == 403
    assert client_for("127.0.0.1").get("/api/health").status_code == 200
    assert client_for("::1").get("/api/health").status_code == 200
    assert client_for("::ffff:127.0.0.1").get("/api/health").status_code == 200


def test_api_model_fields_helper_avoids_deprecated_dunder_fields():
    from reasontree.api import _model_fields

    class V2LikeMeta(type):
        model_fields = {"strategy": object(), "max_nodes": object()}

        @property
        def __fields__(cls):
            raise AssertionError("deprecated __fields__ must not be accessed when model_fields exists")

    class V2LikeModel(metaclass=V2LikeMeta):
        pass

    assert _model_fields(V2LikeModel) == {"strategy", "max_nodes"}
