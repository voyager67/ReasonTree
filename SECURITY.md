# Security Policy

## Supported deployment model

ReasonTree is designed for local, single-user experimentation. The optional API binds to `127.0.0.1` by default and does not implement user authentication, authorization, CSRF protection, or multi-tenant isolation. Do not expose it directly to a LAN, public network, reverse proxy, or shared machine without adding appropriate security controls.

## Secrets and data handling

- Keep provider credentials in process environment variables or a local secret manager.
- Do not commit `.env`, model credentials, prompt corpora, run traces, or private datasets.
- CLI run artifacts are opt-in. Managed API jobs write atomic checkpoints under `~/.reasontree/checkpoints`; checkpoints include prompts and intermediate states, so treat them as potentially sensitive and remove them when no longer needed.
- Requests are sent to the configured provider. A remotely hosted endpoint may process prompts outside your machine. Provider retries may send the same request more than once; configure retry budgets with provider billing and rate limits in mind.
- Custom Python adapters execute with the current process user's permissions. Load only code you trust.
- The Transformers adapter disables `trust_remote_code` and Hub downloads by default. Enabling either setting expands the trust boundary; review model code and provenance first.
- `python_code` uses a restricted AST interpreter in-process. `sandboxed_python` is separate: it uses Docker with `--network=none`, a read-only root filesystem, no host mounts, a non-root UID, dropped Linux capabilities, `no-new-privileges`, and CPU/memory/process/time/output limits. It fails closed if Docker or the configured local image is unavailable; there is no in-process execution fallback.
- Docker containers share the host kernel. The Docker daemon, kernel, image and any privileged host administration remain trusted computing-base components. For hostile multi-tenant code evaluation, use a dedicated sandbox host or microVM and an image pinned by digest. Never mount the Docker socket, host files, credentials, private data or the ReasonTree checkout into candidate containers.
- Candidate source and test harnesses are both executable and must be treated as untrusted. The finite supplied test suite is not a proof of correctness for all possible inputs.
- Domain plugins and custom provider modules are imported trusted Python code with the current process user's permissions. Entry-point discovery is opt-in, not a security boundary.

## Reporting a vulnerability

Use GitHub’s private vulnerability reporting feature when it is enabled, or contact the repository maintainer privately through their GitHub profile. Include the affected version, impact, and reproduction steps. Do not publish exploit details or secrets in a public issue.

## Operational hardening before shared deployment

Add authentication and authorization, CSRF protections, TLS, request quotas, audit controls, isolation of custom adapters, durable job lifecycle management, and explicit data-retention policies before using ReasonTree as a shared service. The current background run registry is in-memory and intended for one local operator; checkpoint files are durable local recovery artifacts, not a multi-tenant job database.
