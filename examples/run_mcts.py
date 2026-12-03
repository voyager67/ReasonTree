"""Run MCTS against your configured model for an exact Game-of-24 task."""

from reasontree.engine import ReasoningEngine
from reasontree.models import SearchConfig
from reasontree.providers.factory import provider_from_env
from reasontree.tasks.game24 import Game24Task


def main() -> None:
    task = Game24Task.create((2, 8, 8, 14))
    result = ReasoningEngine(
        provider_from_env(),
        config=SearchConfig(
            strategy="mcts",
            max_depth=3,
            max_nodes=120,
            branching_factor=6,
            mcts_iterations=80,
            random_seed=7,
        ),
    ).solve(task)
    print(f"status={result.status} verification={result.verification}")
    print(f"nodes={result.metrics.tree_nodes} calls={result.metrics.provider_calls}")
    for step in result.solution_path:
        print(f"{step['id']} | {step['action']} | {step['summary']}")
    if result.found_solution:
        print("Final expression:", result.solution_path[-1]["state"]["remaining"][0]["expression"])
        print("Verifier:", result.solution_path[-1]["verification_note"])


if __name__ == "__main__":
    main()
