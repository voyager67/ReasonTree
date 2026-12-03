# Built-in domain verifiers

The domain verifiers are designed to reject malformed states and incorrect transitions before the search engine retains them. They provide explicit, bounded correctness checks for their stated domain—not universal proof of every model-generated statement.

## Python API

```python
from reasontree.tasks import create_domain_task

task = create_domain_task("arithmetic", {
    "problem": "Compute the target from known values",
    "target": 10,
    "variables": {"x": 2, "y": 3},
})
```

Or instantiate a task class directly. The same factory backs `POST /api/solve-domain` and `reasontree solve-domain`.

## Supported domains and payload schemas

### Game of 24

```json
{"numbers": [2, 8, 8, 14]}
```

Checks every operation using exact rational numbers, operands, item IDs and final result.

### Sudoku

```json
{"grid": [[5,3,0,0,7,0,0,0,0], [6,0,0,1,9,5,0,0,0], [0,9,8,0,0,0,0,6,0], [8,0,0,0,6,0,0,0,3], [4,0,0,8,0,3,0,0,1], [7,0,0,0,2,0,0,0,6], [0,6,0,0,0,0,2,8,0], [0,0,0,4,1,9,0,0,5], [0,0,0,0,8,0,0,7,9]], "require_unique": true}
```

`0` denotes an empty cell. Each transition fills exactly one blank cell, preserves clues, and cannot introduce duplicates in a row, column or 3×3 box. By default, task construction checks that the supplied puzzle has one solution; set `require_unique` false to skip that check. A unique-clue check can be computationally expensive for difficult or malformed puzzles.

### Numbrix

```json
{"grid": [[1,2,3], [0,0,4], [7,6,5]]}
```

`0` denotes an empty cell. The verifier checks value uniqueness, adjacency of known consecutive values, Manhattan-distance and checkerboard-parity feasibility between known clues, and the final orthogonal 1…N² path. It does not certify that a puzzle has a unique completion.

### Arithmetic

```json
{"problem": "Calculate the target", "target": 10, "variables": {"x": 2, "y": 3}}
```

A state carries `steps`, each with an arithmetic `expression` and `result`, then a final `answer`. Expressions support numeric literals, supplied variables, `+`, `-`, `*`, `/`, bounded integer powers and modulo. Operations are evaluated using exact rational arithmetic; `eval`, function calls, attribute access and unknown names are rejected.

### Polynomial identity

```json
{"left": "(x + 2) * (x - 2)", "right": "x**2 - 4"}
```

The verifier expands sparse multivariate polynomials over rational coefficients. It supports `+`, `-`, `*`, division by a non-zero constant, and integer powers 0…8, with expression, degree and term-count limits. It proves identities in this polynomial language only.

### Linear system

```json
{"matrix": [[2,1], [1,-1]], "rhs": [5,1]}
```

The verifier uses exact Gauss–Jordan elimination and requires a consistent system with a unique solution. Candidate vectors are checked exactly. Underdetermined, inconsistent, and nonlinear systems are rejected at task creation or not represented by this task type.

### Propositional logic

```json
{"premises": ["A", "A or B"], "conclusion": "B"}
```

Supports propositional variables, `and`, `or`, `not`, and Boolean constants. Entailment is computed by exhaustive truth-table enumeration with a maximum of 16 variables. A non-entailment result must include the exact counterexample assignment. It does not parse natural-language premises or verify first-order logic.

### Restricted Python code

```json
{"problem": "Implement factorial(n)", "test_cases": [{"args": [1], "expected": 1}, {"args": [5], "expected": 120}]}
```

The candidate supplies a single function named `solve`. The interpreter supports bounded statements (`return`, simple assignment, `if`, `for range`, augmented assignment) and expressions (basic arithmetic, comparisons, collections, indexing, conditionals and approved pure built-ins). It disallows imports, attributes, arbitrary function calls, filesystem/network access, `eval` and `exec`. Loops and interpreter steps are bounded. This is a deliberately limited AST interpreter—not a general Python runtime or an OS-level sandbox. Test fixtures are limited to 256 KB, 200 cases, bounded JSON-like structure, and an aggregate 200,000 interpreter steps. Sequence expansion, integer size, output depth and output size are also capped.

### OS-sandboxed Python code

```json
{
  "problem": "Implement solve(values) to return the sum of the supplied integers.",
  "entry_point": "solve",
  "test_cases": [
    {"args": [[1, 2, 3]], "expected": 6},
    {"args": [[]], "expected": 0}
  ],
  "image": "python:3.12-slim",
  "wall_time_seconds": 8,
  "cpu_seconds": 3,
  "memory_mb": 512,
  "pids_limit": 32
}
```

The initial state contains the problem, immutable tests and entry point, and `source: null`. A candidate must submit a Python source string defining the configured entry point. ReasonTree executes both candidate code and supplied test code inside Docker with networking disabled, a read-only root filesystem, bounded `/tmp`, no host mounts, a non-root UID, dropped Linux capabilities, `no-new-privileges`, and CPU, memory, process, wall-time and output limits. The image must exist locally; pull it manually before the task. For HumanEval-style tasks, supply a `test_harness` string containing `check(candidate)` instead of `test_cases`.

This is a container isolation boundary, not a proof that hostile code cannot exploit a host kernel or container runtime. The Docker daemon, kernel and selected image remain trusted components. Pin images by digest for controlled studies. Treat benchmark test harnesses as executable input. If Docker or the image is missing, ReasonTree fails closed and never falls back to executing untrusted code in the ReasonTree process. The live Docker integration test is skipped on hosts without Docker and the required local image.

### Domain plugins

Third-party domains implement a factory with the signature `create_task(payload: dict) -> ReasoningTask` and register through Python package entry points under `reasontree.domains`. Registration and discovery are opt-in; `reasontree domains --discover-plugins` lists discovered factories, and `reasontree solve-domain my_domain task.json --discover-plugins` uses one. Plugins are trusted Python code imported with the ReasonTree process's permissions; entry-point discovery is not a sandbox. Plugins cannot override built-in domain names.

See [`PHASE3.md`](PHASE3.md) for a complete plugin example and the sandbox threat model.

### Evidence-led scientific reasoning

```json
{
  "question": "Estimate average speed from the supplied observation",
  "evidence": [
    {"id": "observation-1", "description": "Recorded measurement", "facts": {"distance_m": 100, "time_s": 20}}
  ]
}
```

Each appended claim contains `text`, one or more `evidence_ids`, and optional `calculations`:

```json
{
  "text": "The measured average speed is 5 m/s.",
  "evidence_ids": ["observation-1"],
  "calculations": [
    {"expression": "distance_m / time_s", "reported_value": 5, "absolute_tolerance": 0}
  ]
}
```

The verifier checks that evidence IDs exist and that numerical calculations reproduce from numeric facts in the cited records. It does **not** authenticate the source, prove that a cited study is reliable, confirm that claim text semantically follows from the evidence, establish causality, or certify scientific truth. Those tasks require external provenance, scientific review and domain expertise.

## Verification status semantics

- **Verified:** the configured verifier independently checked the relevant transitions and terminal condition.
- **Model-reported:** the provider marked a candidate as complete but no deterministic verifier established the goal.
- **Not found:** no goal was found inside the configured budget. This does not prove that no solution exists.

Do not present all verified tasks as having identical guarantees. The exact guarantee is the one stated for the specific verifier above.
