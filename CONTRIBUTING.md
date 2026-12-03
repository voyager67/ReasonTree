# Contributing

Thanks for considering a contribution. Keep changes focused and verifiable.

1. Read the affected code and its tests before changing behavior.
2. Preserve the provider contract and the distinction between verified and model-reported outcomes.
3. Add deterministic tests for state validation, search budgets, parser edge cases, and failure paths.
4. Do not add telemetry, network calls, dependencies, or persistence without a documented need.
5. Run `python -m pytest -q`, `python -m compileall -q src tests examples`, `ruff check src tests examples`, and `mypy src/reasontree` when available.
6. For AI/ML claims, include the dataset, model identifier, search budget, random seed, baseline, and repeatability limitations. Do not report fixture output as model performance.

New task domains should provide a task specification, a deterministic transition/goal verifier where feasible, a starter dataset, and tests for malformed and adversarial states.
