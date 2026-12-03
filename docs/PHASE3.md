# Phase 3 — Reasoning verification and domain extensibility

Phase 3 adds a common verification contract, explicit domain plugin discovery, and a Docker-backed execution boundary for model-generated Python. It builds on the built-in deterministic verifiers shipped in ReasonTree 0.4.0.

## Delivered capabilities

| Capability | Implementation | Verification boundary |
|---|---|---|
| Sudoku | `tasks/sudoku.py` | Cell transitions, clue preservation, row/column/box constraints, completion; optional uniqueness check at task creation |
| Numbrix | `tasks/numbrix.py` | Unique values, consecutive orthogonal adjacency, distance/parity feasibility, complete 1…N² path |
| Arithmetic | `tasks/math_reasoning.py` | Restricted expression grammar and exact rational evaluation |
| Polynomial identity | `tasks/math_reasoning.py` | Exact sparse polynomial expansion over rational coefficients |
| Linear systems | `tasks/math_reasoning.py` | Exact Gauss–Jordan elimination and candidate verification for unique solutions |
| Propositional logic | `tasks/logic.py` | Exhaustive truth-table entailment, bounded to 16 variables |
| Restricted Python | `tasks/code.py` | Purpose-built AST interpreter; not a general Python runtime |
| Sandboxed Python | `tasks/sandbox.py`, `tasks/sandboxed_python.py` | Candidate and supplied tests execute in a network-disabled, resource-bounded Docker container |
| Scientific evidence | `tasks/scientific.py` | Evidence-ID integrity and reproducible numeric calculations; not scientific truth certification |
| Domain plugins | `tasks/plugins.py` | Runtime registration and opt-in Python entry-point discovery |

## Sandboxed code execution

The `sandboxed_python` domain is intended for candidate programs from HumanEval-style code benchmarks and user-defined programming tasks. It differs from `python_code`:

- `python_code` interprets a deliberately restricted subset of Python inside the ReasonTree process.
- `sandboxed_python` runs arbitrary Python syntax inside a Docker container with no network, a read-only root filesystem, a bounded writable temporary filesystem, dropped Linux capabilities, `no-new-privileges`, a non-root UID, process/memory/CPU/time/output limits, and no host volume mounts or forwarded environment credentials. Images must already exist locally; `--pull=never` prevents implicit image downloads. A temporary container-ID file allows best-effort daemon-side kill/removal if the local Docker client is terminated after a timeout or I/O failure.

The sandbox image must already be present locally. ReasonTree never pulls an image automatically. Example setup:

```bash
# Pull manually and review/pin an immutable image digest for repeatable research.
docker pull python:3.12-slim

reasontree solve-domain sandboxed_python examples/sandboxed_python.json \
  --strategy beam --max-depth 2 --max-nodes 12 --max-provider-calls 30
```

For long-lived or adversarial deployments, configure an image by immutable digest and use a dedicated sandbox host or microVM boundary. Container isolation shares the host kernel; it is defense in depth, not a mathematical guarantee against unknown kernel/container escapes. The Docker daemon and the operator's Docker permissions remain part of the trusted computing base. Test harnesses and benchmark tests are executable code too and must be treated as untrusted input. Never mount the Docker socket, credentials, source checkout, host home directory, or private datasets into candidate containers.

If Docker or the configured image is unavailable, verification fails closed. The system does not fall back to `exec` on the host. The repository tests cover command construction, payload limits, container cleanup requests and fail-closed behavior. A live container execution test is skipped automatically when Docker and the configured local image are unavailable. On release machines where it is skipped, run the sandbox integration test in a separate environment with Docker and the pinned image available; do not claim the live test passed based only on the fail-closed unit tests.

## Domain plugin interface

A domain plugin is a trusted Python factory that accepts a JSON-compatible dictionary and returns a `ReasoningTask` with a verifier. Plugins are discovered only when the operator explicitly enables discovery (`--discover-plugins` or the corresponding API flag).

Example plugin package:

```python
# my_reasoning_plugin/domain.py
from reasontree.tasks.base import ReasoningTask


def create_task(payload: dict) -> ReasoningTask:
    # Construct a task with a verifier that validates transitions and the goal.
    return ReasoningTask(
        name="my-domain",
        objective=payload["question"],
        success_criteria="The domain verifier accepts the final state.",
        initial_state={"answer": None},
        verifier=MyDomainVerifier(payload),
    )
```

Register it in the plugin package's `pyproject.toml`:

```toml
[project.entry-points."reasontree.domains"]
my_domain = "my_reasoning_plugin.domain:create_task"
```

Install the plugin in the same Python environment as ReasonTree, then:

```bash
reasontree domains --discover-plugins
reasontree solve-domain my_domain task.json --discover-plugins
```

Plugin import executes installed Python code with the current user's permissions. Entry-point discovery is not a sandbox. Install only plugins from sources you trust, pin their package versions, and audit their dependencies. Plugin names must be unique; plugins cannot silently override built-in domains.

## Guarantees and non-guarantees

- **Verified** means the specific configured verifier accepted the relevant transitions and terminal state. It does not imply every natural-language explanation is valid.
- Sudoku uniqueness is checked only when requested and is bounded by the puzzle solver's implementation.
- Propositional entailment is exhaustive only within its supported syntax and 16-variable ceiling.
- Arithmetic and polynomial verification are exact within their declared expression grammars and limits; they are not general computer algebra systems.
- Sandboxed code is tested against supplied tests. Passing a finite test suite does not prove program correctness for all inputs.
- Scientific evidence checks record references and arithmetic only. It does not authenticate sources, establish causality, or replace peer review.
- Third-party plugins own their verifier correctness; ReasonTree cannot prove an arbitrary plugin's claims.

See [`DOMAIN_VERIFIERS.md`](DOMAIN_VERIFIERS.md) for payload examples and [`SECURITY.md`](../SECURITY.md) for the execution threat model.
