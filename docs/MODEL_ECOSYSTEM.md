# Model ecosystem and bring-your-own-model setup

ReasonTree does not host models or issue API credentials. Each operator selects the provider, model ID, endpoint and local execution options. The engine sees one provider protocol; vendor-specific request formats remain inside adapters.

## Supported adapters

| Adapter ID | Runtime / API | Credential | Notes |
|---|---|---|---|
| `ollama` | Ollama native `/api/chat` | Usually none on loopback | Local model server; uses Ollama's JSON/JSON-schema format controls |
| `openai-responses` | Native OpenAI Responses API | `OPENAI_API_KEY` | OpenAI platform adapter with Responses output parsing and structured-output fallback |
| `openai-compatible` | Chat Completions | Optional endpoint token | LM Studio, vLLM, llama.cpp, and compatible hosted gateways |
| `anthropic` | Anthropic Messages | `ANTHROPIC_API_KEY` | Native messages and `output_config.format` JSON schema |
| `gemini` | Gemini Interactions | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Current Interactions adapter with schema/JSON/prompt downgrade |
| `gemini-generate-content` | Gemini GenerateContent | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Compatibility adapter for the earlier API |
| `huggingface` | Hugging Face Inference Providers router | `HF_TOKEN` | OpenAI-compatible router; model IDs can include routing suffixes such as `:fastest` |
| `transformers` | Local Transformers causal LM | Optional for cached weights | Loads weights in the ReasonTree process; optional PyTorch/Transformers/Accelerate extra |
| `python-module` | User-supplied Python module | Adapter-managed | Custom code runs with the local process user's privileges; load trusted code only |

ReasonTree's HTTP provider adapters use Python's standard library. Install the optional `api` extra for the local browser interface, `local-transformers` for direct in-process local model loading, and `quantization` for optional bitsandbytes-based 4-bit/8-bit loading. The quantization backend is hardware-, OS- and PyTorch-version-dependent; installing the extra does not make every model quantizable.

## Configure once using `.env`

1. Copy `.env.example` to `.env` in the directory from which the `reasontree` command is launched.
2. Set `REASONTREE_PROVIDER` and `REASONTREE_MODEL`.
3. Set an endpoint in `REASONTREE_BASE_URL` only when using a non-default endpoint.
4. Set the vendor's standard credential variable (for example, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`) or the universal `REASONTREE_API_KEY`.
5. Run `reasontree inspect` before starting a search.

ReasonTree loads `.env` without a dotenv dependency. Existing shell variables take precedence over `.env`. Set `REASONTREE_ENV_FILE` to choose another file. Do not commit `.env`; use restrictive file permissions. API credentials are not returned by diagnostics, emitted in model-list output, or included in benchmark metadata.

Example for a local Ollama model:

```dotenv
REASONTREE_PROVIDER=ollama
REASONTREE_BASE_URL=http://127.0.0.1:11434
REASONTREE_MODEL=qwen2.5:7b
```

Example for a hosted Anthropic model:

```dotenv
REASONTREE_PROVIDER=anthropic
REASONTREE_MODEL=your-model-id
ANTHROPIC_API_KEY=your-key
```

Example for the native OpenAI Responses API:

```dotenv
REASONTREE_PROVIDER=openai-responses
REASONTREE_BASE_URL=https://api.openai.com/v1
REASONTREE_MODEL=your-model-id
OPENAI_API_KEY=your-key
```

The native adapter uses the Responses endpoint; it is distinct from the Chat Completions-compatible adapter. For gateways that expose Chat Completions rather than Responses, select `openai-compatible` and configure that gateway's base URL. See the [OpenAI Responses API reference](https://platform.openai.com/docs/api-reference/responses/create).

Example for the Hugging Face router:

```dotenv
REASONTREE_PROVIDER=huggingface
REASONTREE_MODEL=org/model:fastest
HF_TOKEN=your-token
```

## Capability inspection

```bash
reasontree providers
reasontree hardware
reasontree inspect
reasontree serve
```

The browser workbench offers **Inspect model capabilities & hardware**. The inspector uses read-only provider model-list endpoints where available and reports `supported`, `unsupported` or `unknown` rather than guessing. Endpoint introspection can be disabled by network policy or provider permissions; a failed probe does not mean inference itself cannot work. The selected model is not loaded by `inspect`. Catalog reads are bounded and paginated where the provider exposes cursors; the inspector reports the selected model as available only when it appears in the returned catalog. Model-level context windows, parameter support, rate limits and structured-output compatibility are not exhaustively inferred. A model-list probe can be unavailable even when generation works.

Capability data is intentionally conservative. For example, a generic OpenAI-compatible endpoint is known to speak the chat-completions protocol, but its JSON-schema support is not assumed. Hugging Face may expose provider-level structured-output metadata for a model; the selected route can still differ based on provider availability and model support.

## Structured-output compatibility

The internal contract is a JSON object with a `candidates` array. The adapters map that contract to the provider's own feature:

- OpenAI Responses: `text.format` JSON Schema, then JSON-object format, then prompt-constrained JSON.
- OpenAI-compatible: Chat Completions JSON Schema constrained output, then JSON-object mode, then prompt-constrained JSON.
- Ollama: JSON Schema format, then `format: json`, then prompt-constrained JSON.
- Anthropic: `output_config.format` JSON Schema, then prompt-constrained JSON. Anthropic does not receive a fake JSON-object setting.
- Gemini Interactions: JSON schema response format, then JSON MIME mode, then prompt-constrained JSON.
- Gemini GenerateContent: response schema, then JSON MIME mode, then prompt-constrained JSON.
- Hugging Face router: follows the OpenAI-compatible adapter behavior, subject to the selected model/provider route.
- Transformers: prompt-constrained JSON plus strict local parsing. Model-native grammar support is not claimed.

`REASONTREE_STRUCTURED_OUTPUT` accepts `auto`, `schema`, `json`, or `prompt`. `auto` downgrades only after the endpoint explicitly rejects a structured-output parameter. Authentication failures, rate limits and server errors are not treated as evidence that a schema is unsupported. `schema`, `json` and `prompt` are explicit operator choices and do not silently downgrade. Some models also reject optional sampling parameters such as `temperature` or `seed`; adapters retry without a parameter only when the provider response clearly identifies that specific parameter as unsupported. For compatible Chat Completions endpoints, a recognized `max_tokens` incompatibility is retried as `max_completion_tokens`. The compatibility behavior is intentionally narrow: general invalid-request errors are surfaced rather than guessed around.

All model output is parsed and validated again locally. Structured output reduces malformed responses; it does not establish that generated reasoning or a state transition is correct. Task verifiers remain authoritative.

## Retries, timeouts and failover

- `REASONTREE_TIMEOUT_SECONDS` bounds each network request. It is a per-request timeout, not a global end-to-end deadline for a multi-branch search; use the search runtime budget to bound the whole run.
- Search-level retry settings bound transient retries and exponential backoff.
- HTTP 408, 425, 429, 5xx and recognized connection/timeout failures are classified as transient. Authentication, permission, malformed request and schema validation errors are not retried as transient network failures.
- Optional `REASONTREE_FALLBACKS` is a JSON array of up to five provider configs. A failed request moves to the next provider only for classified transient errors. Failover changes the model/provider and therefore may change output behavior and cost.
- API keys should be injected through environment variables, not JSON fallback specifications. Do not put secrets in `REASONTREE_FALLBACKS`.

Example:

```dotenv
REASONTREE_PROVIDER=openai-compatible
REASONTREE_BASE_URL=https://api.example.com/v1
REASONTREE_MODEL=primary-model
REASONTREE_API_KEY=primary-key
REASONTREE_FALLBACKS='[{"provider":"ollama","model":"qwen2.5:7b","base_url":"http://127.0.0.1:11434"}]'
```

The fallback is explicit. ReasonTree never silently routes a task to an unconfigured vendor or a model that the operator did not choose.

## Local hardware planning

```dotenv
REASONTREE_PROVIDER=transformers
REASONTREE_MODEL=/models/your-instruct-model
REASONTREE_HF_LOCAL_FILES_ONLY=true
REASONTREE_DEVICE_MAP=auto
REASONTREE_RESERVE_VRAM_GIB=1.5
REASONTREE_RESERVE_RAM_GIB=2.0
REASONTREE_LOAD_IN_4BIT=false
REASONTREE_LOAD_IN_8BIT=false
REASONTREE_DTYPE=auto
REASONTREE_OFFLOAD_FOLDER=./model-offload
```

`reasontree inspect` reports CPU count, system RAM, visible CUDA devices and available GPU memory when PyTorch can inspect them. It may also report Apple MPS or Intel XPU availability, but exact accelerator free-memory reporting and automatic memory caps depend on the backend. The Transformers adapter creates conservative `max_memory` caps for `device_map="auto"` where the runtime exposes compatible devices, can offload weights to disk, select a dtype, and request 4-bit or 8-bit loading when a compatible bitsandbytes installation and hardware are available. 4-bit and 8-bit modes are mutually exclusive. The estimate distinguishes checkpoint-index/file sizes from config-derived approximations. It estimates model weights, not full runtime memory.

Memory planning is an estimate, not a guarantee and does not reserve memory against other processes. Actual fit depends on architecture, dtype, quantization kernels, sequence length, KV cache, batch size, attention implementation, runtime fragmentation and concurrent processes. Leave headroom; if a model fails to load, lower context/output budgets, select a smaller or quantized model, or use a local inference server with its own memory controls. Disk offload can make inference substantially slower. `trust_remote_code` is off by default because model repository code executes locally if enabled.

For Ollama, LM Studio, vLLM and llama.cpp, the external runtime controls quantization, device placement and memory scheduling. ReasonTree inspects what those endpoints expose but does not override their hardware decisions.

## User-defined Python adapter

Set `REASONTREE_PROVIDER=python-module` and `REASONTREE_PROVIDER_MODULE=package.module:create_provider`. The factory must return an object with non-empty `name`, `model_name` and a `propose(task, node, *, limit, temperature, seed)` method. An optional `answer(...)` method enables direct-baseline benchmark runs. Custom provider code executes in-process with the same permissions as ReasonTree.

## External API references

Provider request formats and capability details evolve. Check the provider's current documentation and model catalog when upgrading runtimes:

- [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses/create) and [structured outputs](https://platform.openai.com/docs/guides/structured-outputs).
- [Anthropic Messages API](https://platform.claude.com/docs/en/api/messages/create) and [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs).
- [Gemini Interactions API](https://ai.google.dev/gemini-api/docs/interactions), [GenerateContent API](https://ai.google.dev/api/generate-content), and [structured outputs](https://ai.google.dev/gemini-api/docs/structured-output). Native Gemini REST requests send credentials in the `x-goog-api-key` header, not in the URL.
- [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/index) and [Hub API](https://huggingface.co/docs/inference-providers/hub-api).
- [Transformers model loading](https://huggingface.co/docs/transformers/main/models) and [model API](https://huggingface.co/docs/transformers/main_classes/model).
- [Ollama API](https://docs.ollama.com/api).

Supported request formats are tested with mocked responses in the repository. Live requests against vendor accounts are not part of the offline unit-test suite.
