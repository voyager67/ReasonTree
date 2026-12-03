# Research evaluation protocol

ReasonTree includes a research runner for comparing search policies under a shared configuration. It produces experimental observations; it does not ship precomputed improvements or claim that a search strategy is generally superior.

## Experimental design

The `reasontree research` command supports:

- BFS, DFS/backtracking, beam search and MCTS conditions in one report.
- A separate single-pass direct-answer baseline when the provider implements `answer()`.
- Repeated runs over explicit integer seeds and a master seed for the schedule.
- Randomized condition order within each problem/repetition/seed block to reduce systematic order effects; every observation records its `schedule_position` so the executed order is inspectable.
- Named policy ablations. Ablations may change declared policy parameters but cannot alter shared resource ceilings, including MCTS rollout depth/candidate budgets, provider retry count/backoff, or first-solution stopping behavior. Use separate budget-sweep experiments when studying those controls.
- Fresh task/verifier construction for each condition so verifier caches or mutable state are not shared across comparisons.
- Per-condition summaries, per-run observations, dataset-content SHA-256, environment metadata and pairwise comparisons.
- Preflight validation of unique problem IDs, finite JSON values, required answer/scoring fields and domain payloads before provider calls.
- If a converter sidecar exists, verification of its schema, derived filename, derived SHA-256 and converted-record count against the exact JSONL artifact before provider construction. The source-file digest is recorded but cannot be re-verified if the original source file is not retained.

The direct-answer baseline is a reference condition, not a compute-matched search condition. It typically uses one provider call while search uses a bounded sequence of calls. Compare it as a quality/cost anchor and report the budgets explicitly.

## Statistical analysis

- Accuracy is summarized at the problem level. Repeated seeds and repetitions are averaged within each problem before inference; they are not treated as independent benchmark items.
- Confidence intervals use a percentile bootstrap resampling problems (paired differences resample the per-problem differences).
- Pairwise condition comparisons use a two-sided paired sign-flip permutation test on per-problem mean accuracy differences.
- P-values are adjusted over the report's family of pairwise comparisons with the Holm–Bonferroni step-down procedure.
- The report includes paired problem/trial counts. When a condition errors, that run is excluded from the paired test and counted in error metrics; inspect missingness and failure causes before interpretation.

These procedures do not fix dataset contamination, model nondeterminism, benchmark leakage, answer-normalization errors, multiple research questions across separately generated reports, or unmeasured provider-side throttling. A valid sidecar proves consistency between the sidecar and converted artifact, not that the operator-supplied source URL, revision, license declaration or upstream corpus is authentic or legally redistributable. A p-value is not an effect-size substitute. Report accuracy deltas, intervals, error rates, provider calls, input/output token coverage, latency distributions and verification rates together.

## Recommended study protocol

1. **Pre-register the question.** State the hypotheses, primary metric, benchmark split, search strategies, model/runtime version, seeds, resource budgets, exclusion rules and planned ablations before looking at the final test results.
2. **Separate development and test data.** Use a development split to tune prompts and policy parameters. Do not keep tuning against the final test split.
3. **Pin the environment.** Record the ReasonTree Git commit/release, Python version, model ID/revision, provider adapter version, endpoint/runtime settings, OS, CPU, GPU, VRAM, RAM, quantization and dataset artifact hash.
4. **Match compute budgets.** For strategy comparisons, share maximum nodes, depth, provider calls, runtime, branching limits and model settings. Report actual tokens/calls as well as configured ceilings. Use separate budget-sweep experiments when asking how quality changes with compute.
5. **Run multiple seeds and repeat.** Choose the seed list in advance. Keep the same seeds for every condition. Randomized ordering is recorded in the report.
6. **Use independent verification.** Prefer deterministic domain verifiers. Where only exact-match scoring exists, document answer normalization and manually audit a sample of outputs and failures.
7. **Run ablations.** Isolate candidate diversity, value estimator, MCTS rollout policy, backup policy and pruning rather than changing several at once. Preserve the same compute ceilings.
8. **Report failures.** Include timeouts, malformed outputs, provider errors, unverified solutions, empty outputs and token-usage coverage. Do not silently discard unsuccessful runs.
9. **Repeat on another model.** A result on one model/provider/runtime does not establish a general property of ToT or the search strategy.
10. **Publish artifacts.** Release the experiment JSON, dataset manifest, config, scripts, analysis notebook, environment details and exact dataset access instructions subject to licenses and privacy constraints.

## Example commands

Convert a local GSM8K JSONL file (the file must be obtained separately and its source/license recorded):

```bash
reasontree datasets convert gsm8k /data/gsm8k_test.jsonl \
  datasets/derived/gsm8k-test.jsonl --split test --limit 100
```

Run a budget-matched strategy comparison:

```bash
reasontree research datasets/derived/gsm8k-test.jsonl \
  --output experiments/gsm8k-reasontree-0.5.0.json \
  --strategies bfs,dfs,beam,mcts \
  --seeds 42,43,44,45,46 --repetitions 2 \
  --max-depth 6 --max-nodes 100 --branching-factor 4 \
  --max-provider-calls 400 --timeout 180 \
  --bootstrap-samples 5000
```

Create an ablation file, for example:

```json
{
  "default": {},
  "no_diversity": {"candidate_ranking": "score", "diversity_weight": 0.0},
  "task_value": {"value_estimator": "task"},
  "max_backup": {"backup_policy": "max"},
  "sample_rollout": {"rollout_policy": "sample"}
}
```

Then pass `--ablations experiments/ablations.json`. The runner rejects attempts to change shared compute budgets from inside an ablation.

For a code benchmark condition, convert the HumanEval JSONL file to ReasonTree JSONL and ensure the configured Docker sandbox image is available before running. Failed-closed sandbox errors are recorded as failures; they are not silently scored as passing or executed on the host.

## Report checklist

- Dataset name/version, original source URL, split, source artifact SHA-256, converter version and license/permission basis. The CLI validates the derived JSONL hash and record count against its manifest before model initialization; this does not authenticate the original source or declared license.
- Model/provider/runtime exact identifier and revision where available.
- Exact direct/search system-prompt SHA-256 values recorded in the report, plus the ReasonTree package version.
- Hardware/software environment and quantization/device settings.
- Primary metric and all answer/verifier scoring rules.
- Shared search budgets and realized compute metrics.
- Seeds, repetitions, master seed and ablation definitions.
- Accuracy, verified rate, solution rate, error rate, latency p50/p95, provider calls, tokens and token-usage coverage.
- Paired effect sizes, confidence intervals, permutation p-values and Holm-adjusted p-values.
- Failure-case analysis and limitations.

Do not present the synthetic starter benchmark or a one-run smoke test as research evidence. A publishable result requires a pre-specified protocol, a suitable test split, a sufficient number of independent problems, reproducible artifacts, and manual review of scorer validity.
