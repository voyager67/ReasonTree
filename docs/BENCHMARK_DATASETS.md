# Benchmark datasets: acquisition, conversion and rights

ReasonTree does not download, bundle, or redistribute benchmark corpora. `reasontree datasets convert` transforms local JSONL files that the operator already obtained. Keep the original files read-only, record their source and SHA-256, and retain license notices/citations required by the source.

## Supported JSONL formats

| Converter | Expected source fields | ReasonTree scoring | Notes |
|---|---|---|---|
| `gsm8k` | `question`, `answer` | Final numeric string after `####` | Good for grade-school multi-step arithmetic; converter removes comma separators only |
| `math` | `problem` or `question`, and `answer` or `solution` containing `\\boxed{...}` | Conservative normalized exact string | Does not prove symbolic equivalence between different but mathematically equal forms |
| `logiqa` | `context`, `query`/`question`, four `options`, `correct_option`/`label` | Multiple-choice letter | JSONL export from a supported source |
| `logiqa-text` | Original eight-line record format | Multiple-choice letter | Parses the original `Train.txt`, `Eval.txt`, `Test.txt` structure described by the upstream README; no license was found at review time |
| `humaneval` | `task_id`, `prompt`, `entry_point`, `test` | Sandboxed execution | Requires a local Docker runtime and pre-pulled image; test harnesses are executable input |

Examples:

```bash
reasontree datasets convert gsm8k source.jsonl gsm8k-test.jsonl --split test
reasontree datasets convert math source.jsonl math-test.jsonl --split test
reasontree datasets convert logiqa source.jsonl logiqa-test.jsonl --split test
reasontree datasets convert logiqa-text /data/Test.txt logiqa-test.jsonl --split test \
  --source-url https://github.com/lgw863/LogiQA-dataset --source-revision master
reasontree datasets convert humaneval source.jsonl humaneval.jsonl --split test
```

Each conversion writes a `.manifest.json` sidecar containing the original source-file digest, converted-file digest, split, record count, source URL/revision, converter and operator-declared license status. Before a research run, ReasonTree verifies that the sidecar schema, derived filename, derived SHA-256 and record count match the actual JSONL file. The source digest is format-checked but cannot be re-verified unless the original source file is retained. A declared license is explicitly marked unverified; it is not a legal determination.

Inspect a small converted sample before running a full benchmark. For MATH, use an official or independently reviewed answer normalizer if mathematical equivalence (for example, equivalent fractions or algebraic forms) is required; ReasonTree's current normalized-string scorer is deliberately conservative.

## Known source references and licensing notes

- **GSM8K:** [OpenAI's original repository](https://github.com/openai/grade-school-math) describes the dataset format and publishes an MIT license. The repository's answer field uses a final `####` answer delimiter. Cite the accompanying paper, *Training Verifiers to Solve Math Word Problems* (arXiv:2110.14168), when publishing results. See the [source license](https://github.com/openai/grade-school-math/blob/master/LICENSE) and [dataset structure](https://www.tensorflow.org/datasets/catalog/gsm8k).
- **MATH:** [The Hendrycks et al. repository](https://github.com/hendrycks/math) contains the NeurIPS 2021 paper reference and an MIT `LICENSE` file for the repository. Do not assume the repository's software license alone settles every right associated with the underlying contest questions or a third-party mirror. Record the exact corpus source and verify its redistribution terms before uploading any data.
- **LogiQA:** The [original repository](https://github.com/lgw863/LogiQA-dataset) documents an eight-line-per-example text format and ReasonTree supports this format through `logiqa-text`. At review time, no license was found in its repository metadata; a Hugging Face loader also labels the original source as having no license. Do not redistribute it without obtaining clear permission. [LogiQA 2.0](https://github.com/csitfun/LogiQA2.0) states CC BY-NC-SA 4.0; that is non-commercial and share-alike, so it is not a general-purpose permissive substitute.
- **HumanEval:** The [OpenAI HumanEval repository](https://github.com/openai/human-eval) includes an MIT license. Its execution harness runs model-generated code; use the ReasonTree OS sandbox or another audited isolation boundary and never execute candidate code directly on the host.

Licenses and access terms can change, and mirrors may not have the same terms as the upstream source. Re-check the actual version you download and its dataset card before commercial use or redistribution. This file is not legal advice.

## Hugging Face dataset publication

Prefer publishing **your derived evaluation manifest and scripts** rather than re-uploading third-party question corpora. If redistribution is permitted and you decide to publish a dataset, include a dataset card that states:

- upstream source, version/commit, source URL and citations;
- exact license identifier and a copy/link to required notices;
- transformations, removed/normalized fields, split mapping and record counts;
- SHA-256 checksums for source and derived files;
- intended tasks, languages, known limitations, contamination risks and biases;
- whether any rows contain executable source or test harnesses;
- a reproducible conversion command and ReasonTree version.

Hugging Face's [dataset-card guide](https://huggingface.co/docs/hub/main/datasets-cards) recommends documenting dataset contents, provenance, license, language, size and potential biases. Never mark an unknown license as MIT or infer permission from the fact that a file is publicly downloadable.

### Answer normalization boundary

`exact_normalized` and `math_normalized` compare numeric values across common scalar formatting differences: integer/decimal strings, comma separators, simple rational strings, and simple `\\frac`/`\\dfrac` LaTeX fractions. They unwrap a simple `\\boxed{...}` final answer. They do not establish equivalence for general algebraic expressions, radicals, trigonometric forms, units, sets, tuples, matrices, or proof objects. For MATH and other symbolic datasets, use the official benchmark grader or a reviewed, domain-specific scorer and record that choice in the experiment protocol. Multiple-choice scoring normalizes the answer label only.
