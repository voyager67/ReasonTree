# ReasonTree

**Reason beyond a single path.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.5.0-informational.svg)](CHANGELOG.md)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-4b5563.svg)](#development-and-verification)
[![Research software](https://img.shields.io/badge/status-research%20software-7057ff.svg)](docs/RESEARCH_PROTOCOL.md)

ReasonTree is a **local-first, model-agnostic Tree-of-Thought (ToT) search and evaluation framework**. It separates model-driven candidate generation from search policy, task-specific verification, and experimental analysis. Operators connect a model runtime they control; ReasonTree explores alternative states under explicit budgets, retains inspectable traces, and evaluates terminal outcomes through domain verifiers where available.

![ReasonTree workspace preview](docs/assets/reasontree-workspace.png)

<p align="center">
  <strong>Search · Inspect · Verify · Evaluate</strong><br>
  <a href="docs/assets/reasontree-demo.mp4">Watch the 11-second project walkthrough (MP4)</a> ·
  <a href="docs/assets/architecture.svg">System architecture</a> ·
  <a href="docs/assets/validation-overview.svg">Release validation</a> ·
  <a href="docs/assets/social-preview.png">GitHub social preview</a>
</p>

[![ReasonTree walkthrough](docs/assets/reasontree-demo.gif)](docs/assets/reasontree-demo.mp4)

> **Preview disclosure:** The workspace preview and walkthrough GIF/MP4 above use a synthetic offline fixture to demonstrate the interface and result semantics. They are not benchmark evidence. The **Live local captures** below are real screenshots taken from a local `reasontree serve` session on Windows 11 (`http://127.0.0.1:8765`).

<details>
<summary>Live local captures (real localhost workbench on Windows 11)</summary>

**1. Live local workbench (`reasontree serve` at `http://127.0.0.1:8765`)**

![Live local workbench home](docs/assets/live-workbench-home.png)

**2. Live `/api/capabilities` provider & hardware diagnostics panel**

![Live provider capabilities and hardware inspection](docs/assets/live-capabilities-panel.png)

**3. Live `openai-responses · gpt-4o-mini` run showing automatic retry/backoff (`3 Model calls`), live HTTP 429 error reporting, state inspector, and checkpoint resume**

![Live OpenAI Responses run with retry, error banner, and checkpoint resume](docs/assets/live-openai-retry-error.png)

</details>

<details>
<summary>Additional synthetic interface views</summary>

![Cancellation and checkpoint resume](docs/assets/reasontree-cancel-resume.png)

![Search controls and MCTS policies](docs/assets/reasontree-phase1-controls.png)

![Responsive workbench layout](docs/assets/reasontree-responsive.png)

</details>

## At a glance

- **Search policies:** breadth-first search (BFS), depth-first search with backtracking (DFS), diversity-aware beam search, and Monte Carlo Tree Search (MCTS).
- **Search control:** bounded node, depth, provider-call, runtime, rollout and backtrack budgets; adaptive pruning; deduplication; cooperative cancellation; atomic cycle-checked checkpoint/resume.
- **Configurable MCTS:** rollout policies, task/provider/hybrid value estimators, UCB exploration, and mean, maximum or discounted backup.
- **Bring your own model:** hosted APIs (OpenAI Responses, OpenAI-compatible, Anthropic, Gemini, Hugging Face Router), local inference servers (Ollama, LM Studio, vLLM, llama.cpp), local Transformers weights, and trusted custom Python adapters.
- **Task verification:** Game of 24, Sudoku, Numbrix, exact arithmetic and selected algebra/linear-system tasks, propositional logic, restricted Python, Docker-sandboxed Python, and evidence-linked numerical checks.
- **Research runner:** paired multi-strategy experiments, randomized condition order, repeated seeds, confidence intervals, permutation tests, multiple-comparison correction, and dataset/prompt provenance.
- **Inspectable outputs:** state graph, selected path, verification status, provider usage, latency, search cost and experiment reports.

ReasonTree does not claim that a larger search tree guarantees better reasoning. Search scores are ranking utilities, not calibrated probabilities; a terminal answer is marked verified only when the configured task verifier accepts it.

## System architecture

![ReasonTree system architecture](docs/assets/architecture.svg)

The runtime has four main layers:

1. **Entry points** — CLI, Python API and an optional loopback-only local browser workbench.
2. **Search engine** — structured candidate validation, state deduplication, scoring, diversity ranking, budget enforcement, cancellation and recovery.
3. **Model and task adapters** — operator-selected provider/model runtimes plus domain-specific verifiers.
4. **Research layer** — controlled strategy comparisons, provenance tracking and statistical analysis.

## Search engine

| Strategy | Implementation | Intended use |
|---|---|---|
| **BFS** | Depth-ordered frontier with canonical-state deduplication | Shallow search and transparent layer expansion |
| **DFS** | Explicit stack and bounded backtracking | Deep branches when memory/frontier growth must remain bounded |
| **Beam search** | Bounded frontier, adaptive score pruning, MMR and novelty ranking | Best-first exploration under a fixed frontier budget |
| **MCTS** | UCB selection, provider-guided rollouts, configurable value estimation and backup | Iterative allocation of search effort across branches |

Shared controls include maximum depth, accepted nodes, branching factor, beam width, provider calls, wall-clock budget, backtracks, rollout depth/candidates, retries, and checkpoint cadence. Search results expose explored nodes, rejected proposals, duplicates, pruned candidates, selected path, provider usage, and verification state.

MCTS rollouts are provider-guided playouts, not exact simulations of arbitrary natural-language environments. Value estimates and provider scores are heuristics. Lexical and structural diversity features do not guarantee semantic diversity. Cancellation is cooperative: adapters that cannot interrupt an in-flight request remain bounded by their request timeout.

See [Phase 1 implementation audit](docs/PHASE1.md) and [search-engine details](docs/SEARCH_ENGINE.md).

## Model ecosystem: bring your own model

ReasonTree does not host inference, distribute model weights, issue credentials, or provide an API quota. Each operator configures their own endpoint/model and credentials on the machine running ReasonTree.

| Adapter | Runtime / API | Notes |
|---|---|---|
| `openai-responses` | OpenAI Responses API | Native Responses request and response handling |
| `openai-compatible` | Chat Completions-compatible endpoints | OpenAI-compatible servers and gateways, including local and hosted runtimes |
| `anthropic` | Anthropic Messages API | Native message adapter and structured-output mapping |
| `gemini` | Gemini Interactions API | Current Interactions adapter |
| `gemini-generate-content` | Gemini GenerateContent | Compatibility adapter for the earlier API |
| `huggingface` | Hugging Face Inference Providers router | Operator-selected routed model |
| `ollama` | Ollama native chat API | Local model server |
| `transformers` | Hugging Face Transformers | Loads selected local weights in the ReasonTree process |
| `python-module` | Custom Python adapter | Trusted extension code supplied by the operator |

The provider layer includes conservative capability inspection, model-catalog discovery where available, a shared structured-output contract, format downgrade only after recognized compatibility errors, transient retries, configurable failover, and local `.env` loading. The Transformers path provides hardware diagnostics, RAM/VRAM-aware placement estimates, memory reserves, dtype/device-map controls, optional 4-bit/8-bit loading and disk offload where supported by the selected runtime.

Capability probes can be restricted by provider permissions or network policy; `unknown` does not mean inference is unavailable. Memory estimates cover model weights and planning headroom, not every runtime allocation, KV cache, fragmentation pattern or model-specific dependency. A model's practical compatibility and speed depend on its architecture, context length, inference server, hardware, account and provider policy.

See [Model ecosystem setup](docs/MODEL_ECOSYSTEM.md) and [`.env.example`](.env.example).

## Built-in verification domains

| Domain | What is checked | Verification boundary |
|---|---|---|
| **Game of 24** | Operand use, operation legality, exact rational arithmetic and target | Arithmetic puzzle verifier, not general symbolic reasoning |
| **Sudoku** | Cell transitions, clue preservation, row/column/box constraints, completion; optional uniqueness check | Supported Sudoku grid format and solver limits |
| **Numbrix** | Unique values, consecutive orthogonal adjacency, path feasibility and complete 1…N² path | Does not prove uniqueness of every puzzle |
| **Arithmetic** | Bounded expression grammar and exact rational evaluation | Not an unrestricted computer algebra system |
| **Polynomial identity** | Exact sparse polynomial expansion over rational coefficients | Supported polynomial grammar and expression limits |
| **Linear systems** | Exact Gauss–Jordan solution checking for unique solutions | Not nonlinear or underdetermined systems |
| **Propositional logic** | Exhaustive truth-table entailment and counterexamples | Propositional syntax, bounded to 16 variables |
| **Restricted Python** | Purpose-built AST interpreter with bounded fixtures and execution steps | Not arbitrary Python or OS isolation |
| **Sandboxed Python** | Candidate and test harness inside a network-disabled, resource-bounded Docker container | Finite tests do not prove program correctness; Docker shares the host kernel |
| **Scientific evidence** | Evidence-ID traceability and reproducible numerical calculations | Does not authenticate sources or certify scientific truth |

All domains use a common task/verifier interface. Trusted third-party domain plugins can be discovered through opt-in Python entry points; plugins execute with the local process user's permissions and are not sandboxed by plugin discovery.

For OS-isolated Python, Docker and the configured image must already be installed locally. ReasonTree fails closed if the runtime/image is missing; it does not execute candidate code on the host as a fallback. Pin images by digest for controlled studies and use a dedicated sandbox host or microVM for higher-assurance hostile-code workloads.

Payload examples and exact guarantees are documented in [Domain verifiers](docs/DOMAIN_VERIFIERS.md) and [Phase 3](docs/PHASE3.md).

## Quick start (local setup)

### Requirements

- Python 3.10 or newer (verified on Windows 11 Python 3.12 and Linux Python 3.11; CI matrix covers Python 3.10–3.13).
- A model runtime (local Ollama/LM Studio or a hosted API key) for live generation; optional for the deterministic offline demo.
- Docker only for the `sandboxed_python` verifier.

### 1. Clone and install

**Windows PowerShell:**

```powershell
git clone https://github.com/voyager67/ReasonTree.git
cd ReasonTree
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[api]"
```

**macOS / Linux:**

```bash
git clone https://github.com/voyager67/ReasonTree.git
cd ReasonTree
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[api]"
```

### 2. Run the offline demo (no API key required)

```bash
reasontree demo --verbose
```

This deterministic Game-of-24 demonstration does not call an LLM and is not an LLM benchmark.

### 3. Configure your model provider & API key

Copy `.env.example` to `.env` in the repository root and keep `.env` private (both `.env` and `.env.*` are already in `.gitignore`).

> **Important `.env` note:** `.env.example` starts with `REASONTREE_PROVIDER=ollama` uncommented at the top. If you switch to OpenAI, Anthropic, Gemini, or Hugging Face, **replace or comment out** the top three `ollama` lines—ReasonTree keeps the first definition it reads for each key, and shell environment variables always take precedence over `.env`. On Windows, make sure your editor saves the file as `.env` (not `.env.txt`).

**Option A — Local Ollama (no API key needed):**

```dotenv
REASONTREE_PROVIDER=ollama
REASONTREE_BASE_URL=http://127.0.0.1:11434
REASONTREE_MODEL=qwen2.5:7b
```

**Option B — Native OpenAI Responses API (`.env`):**

```dotenv
REASONTREE_PROVIDER=openai-responses
REASONTREE_BASE_URL=https://api.openai.com/v1
REASONTREE_MODEL=gpt-4o-mini
OPENAI_API_KEY=your-openai-api-key
```

**Option C — Anthropic / Gemini / Hugging Face (`.env`):**

```dotenv
# Anthropic Messages API
REASONTREE_PROVIDER=anthropic
REASONTREE_MODEL=claude-sonnet-4-20250514
ANTHROPIC_API_KEY=your-anthropic-api-key

# Google Gemini Interactions API
# REASONTREE_PROVIDER=gemini
# REASONTREE_MODEL=gemini-2.5-flash
# GEMINI_API_KEY=your-gemini-api-key

# Hugging Face Inference Providers Router
# REASONTREE_PROVIDER=huggingface
# REASONTREE_MODEL=org/model:fastest
# HF_TOKEN=your-hf-token
```

**Quick session-only setup in Windows PowerShell (no `.env` file needed):**

```powershell
$env:REASONTREE_PROVIDER="openai-responses"
$env:REASONTREE_BASE_URL="https://api.openai.com/v1"
$env:REASONTREE_MODEL="gpt-4o-mini"
$env:OPENAI_API_KEY="your-openai-api-key"
```

### 4. Inspect, solve, and launch the local browser workbench

```bash
reasontree providers
reasontree hardware
reasontree inspect
reasontree solve "If 3x + 7 = 22, find x and verify your answer." --strategy beam --max-depth 3 --max-nodes 12
reasontree serve
```

Then open **`http://127.0.0.1:8765`** in your browser.

The local API enforces loopback-only access (`127.0.0.1`, `localhost`, `::1`) on **both** the client IP address and the `Host` header, rejects cross-origin API requests, and `reasontree serve` refuses non-loopback `--host` binding. Credentials are read only by the backend process and are never returned to the browser.

### 5. Run a verifiable domain task

```bash
reasontree domains
reasontree solve-domain arithmetic examples/domain_payloads/arithmetic.json \
  --strategy beam --max-depth 3 --max-nodes 30
```

For sandboxed code, pull and review the image explicitly before running a task:

```bash
docker pull python:3.12-slim
reasontree solve-domain sandboxed_python examples/sandboxed_python.json \
  --strategy beam --max-depth 2 --max-nodes 12 --max-provider-calls 30
```

The sandbox does not pull images implicitly and fails closed when the configured image is unavailable. See the sandbox threat model in [Phase 3](docs/PHASE3.md) and [Security](SECURITY.md).

## Research questions the framework supports

ReasonTree is designed to make the following questions experimentally inspectable; the repository does not claim that they have already been answered:

1. **Search policy:** Under shared node, depth, provider-call and runtime ceilings, how do BFS, DFS, beam search and MCTS differ in verified task success and search cost?
2. **Policy components:** How do value estimation, rollout policy, backup rule, candidate diversity and pruning affect outcomes when varied independently?
3. **Verification:** How often do model-reported terminal candidates pass an independent task verifier, and what failure patterns remain?
4. **Model/runtime interaction:** How do provider, model revision, local hardware and inference settings change the quality-cost trade-off?

These are research questions, not results. Any conclusion requires a pre-specified protocol, suitable datasets, pinned model/runtime revisions, repeated runs and transparent reporting of errors and compute usage.

## Research evaluation

The project includes two complementary evaluation paths:

- `reasontree benchmark` compares a separate one-call direct-answer baseline with one selected ToT strategy.
- `reasontree research` compares BFS, DFS, beam and MCTS under shared search ceilings, repeated seeds and randomized condition order, with optional policy ablations.

The research runner records per-problem outcomes, search cost, provider calls, token usage where reported, latency, prompt hashes, dataset hashes and hardware/software metadata. Statistical analysis includes problem-level paired differences, percentile bootstrap confidence intervals, sign-flip permutation tests and Holm–Bonferroni correction. Repeated runs are aggregated within each problem before paired inference so seeds are not treated as independent benchmark items.

Example: convert a locally obtained GSM8K test split and run paired strategy comparisons.

```bash
reasontree datasets convert gsm8k /data/gsm8k-test.jsonl \
  datasets/derived/gsm8k-test.jsonl --split test --limit 100

reasontree research datasets/derived/gsm8k-test.jsonl \
  --output experiments/gsm8k-research.json \
  --strategies bfs,dfs,beam,mcts \
  --seeds 42,43,44,45,46 --repetitions 2 \
  --max-depth 6 --max-nodes 100 --branching-factor 4 \
  --max-provider-calls 400 --timeout 180 --bootstrap-samples 5000 \
  --ablations examples/ablations.json
```

The direct-answer baseline is a reference quality/cost anchor, not a compute-matched search strategy. A small starter dataset, one seed, or synthetic fixture is not evidence of a general reasoning improvement. For research claims, pin model and runtime revisions, pre-specify the primary metric and analysis, use a suitable held-out split, repeat experiments, report realized compute budgets, inspect failure cases, validate scoring rules, and publish reproducibility artifacts.

ReasonTree does **not** include precomputed benchmark results and makes no claim that ToT, MCTS or any search strategy generally outperforms direct prompting. The research protocol is documented in [`docs/RESEARCH_PROTOCOL.md`](docs/RESEARCH_PROTOCOL.md); benchmark source formats, licenses and provenance are covered by [`docs/BENCHMARK_DATASETS.md`](docs/BENCHMARK_DATASETS.md).

## Architecture and project layout

```text
ReasonTree/
├── src/reasontree/
│   ├── engine.py          # BFS, DFS, beam, MCTS, checkpoint and recovery
│   ├── models.py          # Search configuration, nodes, metrics and results
│   ├── providers/         # Hosted APIs, local runtimes and custom adapters
│   ├── tasks/             # Verifiers, Docker sandbox and trusted plugin registry
│   ├── research.py        # Paired experiments and statistical analysis
│   ├── datasets.py        # Offline dataset conversion and provenance
│   ├── evaluation.py      # Direct baseline and single-strategy benchmark
│   ├── api.py             # Loopback-only FastAPI endpoints and managed runs
│   ├── cli.py             # Command-line interface
│   └── web/               # Packaged browser workbench served by the local API
├── examples/              # Provider, search and domain examples
├── benchmarks/            # Small starter benchmark (not a research result)
├── docs/                  # Algorithms, model setup, verification and research protocol
├── tests/                 # Engine, provider, API, verifier and research tests
├── .github/workflows/     # Python 3.10–3.13 CI matrix
└── README.md
```

## Development and verification

![ReasonTree v0.5.0 release validation overview](docs/assets/validation-overview.svg)

```bash
python -m pip install -e ".[dev,api]"
ruff check src tests examples
python -m mypy src/reasontree
python -m compileall -q src tests examples
python -m pytest -q
python -m pip wheel . --no-deps --wheel-dir dist
```

The core package uses only the Python standard library. FastAPI/Uvicorn and PyTorch/Transformers are optional extras. Install `.[local-transformers]` for direct Transformers loading and `.[local-transformers,quantization]` for optional bitsandbytes-based 4-bit/8-bit loading where supported. CI is configured for Python 3.10–3.13 and runs lint (`ruff`), type checking (`mypy`), compilation, tests, an offline CLI smoke test, and wheel build.

At the current 0.5.0 validation (verified on Windows 11 with Python 3.12.10 and Linux with Python 3.11.2), **`ruff check` passed with 0 errors, `mypy` passed with 0 issues across all 43 source files, `pip wheel` built cleanly, and 217 tests passed with 1 live Docker integration test skipped** because Docker and `python:3.12-slim` were not both active in the validation environment. The skip is not reported as a successful live sandbox run; re-run `pytest tests/test_phase3_research.py -k docker` on a Docker-enabled host with the configured image available.

## Research integrity, security and limitations

- Model outputs are candidate proposals. A model saying “solved” is not proof; the configured verifier defines the guarantee for that task.
- Search utility scores are not calibrated probabilities. Search can miss a solution, and adaptive pruning can discard a branch that later would have succeeded.
- Domain verifiers are bounded by their documented syntax, state constraints and resource limits. Scientific evidence checks arithmetic and references only; they do not validate scientific truth.
- The code AST interpreter is a restricted language subset. Docker sandboxing improves isolation but shares the host kernel; it is not a guarantee against every kernel/container escape.
- The local API is a loopback-only, single-user development service. It enforces loopback client IPs and `Host` headers and does not provide multi-user authentication or multi-tenant isolation; do not expose it directly to a public network.
- Custom provider modules and domain plugins are trusted Python code and execute with the local process user's permissions.
- Checkpoints and saved traces can contain prompts and intermediate task state. Treat them as potentially sensitive local data.
- ReasonTree does not ship telemetry, hosted accounts, model weights, API credentials or an inference quota.

See [`SECURITY.md`](SECURITY.md) for operational guidance and vulnerability-reporting guidance.

## Documentation

- [Phase 1 — Search engine implementation audit](docs/PHASE1.md)
- [Phase 2 — Model ecosystem and BYOM setup](docs/MODEL_ECOSYSTEM.md)
- [Phase 3 — Domain verification and sandbox](docs/PHASE3.md)
- [Search algorithms and controls](docs/SEARCH_ENGINE.md)
- [Domain verifier schemas and guarantees](docs/DOMAIN_VERIFIERS.md)
- [Research evaluation protocol](docs/RESEARCH_PROTOCOL.md)
- [Benchmark datasets, licenses and provenance](docs/BENCHMARK_DATASETS.md)
- [Security policy](SECURITY.md)
- [Contributing guide](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## License

MIT. See [`LICENSE`](LICENSE).
