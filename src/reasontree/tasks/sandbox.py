"""Docker-backed isolated Python execution for untrusted benchmark candidates.

The runtime intentionally fails closed when Docker or the requested image is not
already available. It never mounts host files, forwards environment secrets, pulls
images automatically, or enables networking inside the candidate container.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any


class SandboxUnavailableError(RuntimeError):
    """The required OS sandbox runtime or pinned image is unavailable."""


class SandboxExecutionError(RuntimeError):
    """The sandbox failed, timed out, or exceeded a configured execution limit."""


@dataclass(frozen=True, slots=True)
class SandboxLimits:
    image: str = "python:3.12-slim"
    wall_time_seconds: float = 8.0
    cpu_seconds: int = 3
    memory_mb: int = 512
    pids_limit: int = 32
    output_bytes: int = 128_000
    source_bytes: int = 32_000

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._/:@-]{1,200}", self.image):
            raise ValueError("sandbox image must be a simple image reference")
        if not math.isfinite(self.wall_time_seconds) or not 0.1 <= self.wall_time_seconds <= 120:
            raise ValueError("wall_time_seconds must be between 0.1 and 120")
        if not 1 <= self.cpu_seconds <= 60:
            raise ValueError("cpu_seconds must be between 1 and 60")
        if not 64 <= self.memory_mb <= 8192:
            raise ValueError("memory_mb must be between 64 and 8192")
        if not 4 <= self.pids_limit <= 256:
            raise ValueError("pids_limit must be between 4 and 256")
        if not 1024 <= self.output_bytes <= 2_000_000:
            raise ValueError("output_bytes must be between 1 KB and 2 MB")
        if not 1 <= self.source_bytes <= 1_000_000:
            raise ValueError("source_bytes must be between 1 byte and 1 MB")


_RUNNER = r'''import contextlib, io, json, math, sys, traceback
try:
    import resource
except ImportError:
    resource = None

payload = json.load(sys.stdin)
limits = payload["limits"]
if resource is not None:
    resource.setrlimit(resource.RLIMIT_CPU, (limits["cpu_seconds"], limits["cpu_seconds"] + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        if hasattr(resource, "RLIMIT_AS"):
            memory = limits["memory_mb"] * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    except (ValueError, OSError):
        pass

class CappedWriter:
    def __init__(self, cap): self.cap, self.size = cap, 0
    def write(self, value):
        text = str(value)
        self.size += len(text.encode("utf-8", "replace"))
        if self.size > self.cap: raise RuntimeError("candidate output limit exceeded")
        return len(text)
    def flush(self): pass
    def isatty(self): return False

captured = CappedWriter(limits["output_bytes"])
result = {"ok": False, "passed": 0, "total": 0, "detail": ""}
try:
    source = payload["source"]
    if payload.get("test_harness") is not None:
        candidate_ns = {"__name__": "__reasontree_candidate__"}
        harness_ns = {"__name__": "__reasontree_harness__"}
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            exec(compile(source, "<candidate>", "exec"), candidate_ns, candidate_ns)
            entry = payload["entry_point"]
            candidate_fn = candidate_ns.get(entry)
            if not callable(candidate_fn):
                raise ValueError("candidate entry point is missing or not callable")
            exec(compile(payload["test_harness"], "<test-harness>", "exec"), harness_ns, harness_ns)
            check = harness_ns.get("check")
            if not callable(check):
                raise ValueError("test harness must define a callable check(candidate) function")
            check(candidate_fn)
        result.update(ok=True, passed=1, total=1, detail="HumanEval-style check(candidate) harness passed.")
    else:
        cases = payload["test_cases"]
        result["total"] = len(cases)
        for index, case in enumerate(cases):
            namespace = {"__name__": "__reasontree_candidate__"}
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                exec(compile(payload["source"], "<candidate>", "exec"), namespace, namespace)
                function = namespace.get(payload["entry_point"])
                if not callable(function): raise ValueError("candidate entry point is missing")
                actual = function(*case["args"])
            expected = case["expected"]
            if (isinstance(actual, bool) != isinstance(expected, bool)) or actual != expected:
                raise AssertionError("case %d failed: expected %r, received %r" % (index + 1, expected, actual))
            result["passed"] += 1
        result.update(ok=True, detail="All supplied test cases passed in the OS sandbox.")
except BaseException as exc:
    result["detail"] = (type(exc).__name__ + ": " + str(exc))[:2000]
print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
'''


class DockerSandboxRunner:
    """Run Python candidate code in a network-disabled, read-only Docker container."""

    def __init__(self, limits: SandboxLimits | None = None, *, executable: str = "docker") -> None:
        self.limits = limits or SandboxLimits()
        self.executable = executable
        self._image_checked = False

    def _docker(self) -> str:
        path = shutil.which(self.executable)
        if not path:
            raise SandboxUnavailableError(
                "Docker CLI is unavailable. Install Docker and pull the configured sandbox image; "
                "ReasonTree will not fall back to in-process execution."
            )
        return path

    def _ensure_image(self, docker: str) -> None:
        if self._image_checked:
            return
        try:
            inspected = subprocess.run(
                [docker, "image", "inspect", self.limits.image],
                capture_output=True, text=True, timeout=5, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxUnavailableError(f"Could not inspect sandbox image: {exc}") from exc
        if inspected.returncode != 0:
            raise SandboxUnavailableError(
                f"Sandbox image {self.limits.image!r} is not present locally. Pull it explicitly; "
                "ReasonTree never downloads execution images automatically."
            )
        self._image_checked = True

    def build_command(self, docker: str | None = None, *, cidfile: str | None = None) -> list[str]:
        executable = docker or self._docker()
        limits = self.limits
        command = [executable, "run", "--rm", "-i", "--pull=never"]
        if cidfile is not None:
            command.extend(["--cidfile", cidfile])
        command.extend([
            "--network=none", "--read-only",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=32m,mode=1777",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--pids-limit", str(limits.pids_limit),
            "--memory", f"{limits.memory_mb}m", "--memory-swap", f"{limits.memory_mb}m",
            "--cpus", "1", "--user", "65534:65534", "--workdir", "/tmp",
            "--env", "HOME=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--env", "PYTHONNOUSERSITE=1", limits.image,
            "python", "-I", "-S", "-c", _RUNNER,
        ])
        return command

    def run(
        self,
        source: str,
        *,
        entry_point: str = "solve",
        test_cases: list[dict[str, Any]] | None = None,
        test_harness: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(source, str) or len(source.encode("utf-8")) > self.limits.source_bytes:
            raise ValueError("candidate source exceeds the configured source-size limit")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", entry_point):
            raise ValueError("entry_point must be a valid Python identifier")
        if (test_harness is None) == (test_cases is None):
            raise ValueError("provide exactly one of test_cases or test_harness")
        if test_harness is not None and len(test_harness.encode("utf-8")) > 128_000:
            raise ValueError("test harness exceeds 128 KB")
        cases = test_cases or []
        if test_cases is not None and (not 1 <= len(cases) <= 500):
            raise ValueError("provide between 1 and 500 test cases")
        payload = {
            "source": source, "entry_point": entry_point, "test_cases": cases,
            "test_harness": test_harness,
            "limits": {"cpu_seconds": self.limits.cpu_seconds, "memory_mb": self.limits.memory_mb,
                       "output_bytes": self.limits.output_bytes},
        }
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        if len(encoded) > 1_000_000:
            raise ValueError("sandbox request exceeds the 1 MB input budget")
        docker = self._docker()
        self._ensure_image(docker)
        cid_dir = tempfile.mkdtemp(prefix="reasontree-sandbox-")
        cidfile = os.path.join(cid_dir, "container.cid")
        try:
            command = self.build_command(docker, cidfile=cidfile)
            return self._run_limited(command, encoded, cidfile=cidfile, docker=docker)
        finally:
            shutil.rmtree(cid_dir, ignore_errors=True)

    def _cleanup_container(self, docker: str | None, cidfile: str | None) -> None:
        """Best-effort terminate/remove a daemon-side container after client failure."""
        if docker is None or cidfile is None:
            return
        try:
            with open(cidfile, encoding="ascii") as handle:
                container_id = handle.read().strip()
        except OSError:
            return
        if not re.fullmatch(r"[0-9a-f]{12,64}", container_id):
            return
        # `docker run --rm` removes normally exited containers. These explicit
        # cleanup calls cover a forcibly terminated client on timeout/error.
        for action in ("kill", "rm"):
            command = [docker, action, "-f", container_id] if action == "rm" else [docker, action, container_id]
            try:
                subprocess.run(command, capture_output=True, timeout=3, check=False)
            except (OSError, subprocess.TimeoutExpired):
                continue

    def _run_limited(
        self, command: list[str], input_data: bytes, *, cidfile: str | None = None, docker: str | None = None
    ) -> dict[str, Any]:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        for win_key in ("SYSTEMROOT", "COMSPEC", "WINDIR"):
            if win_key in os.environ:
                env[win_key] = os.environ[win_key]
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                close_fds=True, env=env,
            )
        except OSError as exc:
            raise SandboxUnavailableError(f"Could not start Docker sandbox: {exc}") from exc
        if process.stdin is None or process.stdout is None or process.stderr is None:
            raise SandboxExecutionError("sandbox process pipes were not initialized")

        stdout_buf = bytearray()
        stderr_buf = bytearray()
        lock = threading.Lock()
        total_output = 0
        output_exceeded = threading.Event()

        def write_stdin() -> None:
            assert process.stdin is not None
            try:
                if input_data:
                    process.stdin.write(input_data)
                process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    process.stdin.close()
                except OSError:
                    pass

        def read_stream(stream: Any, target: bytearray) -> None:
            nonlocal total_output
            try:
                while True:
                    chunk = stream.read(8192)
                    if not chunk:
                        break
                    with lock:
                        if total_output + len(chunk) > self.limits.output_bytes:
                            output_exceeded.set()
                            try:
                                process.kill()
                            except OSError:
                                pass
                            break
                        total_output += len(chunk)
                        target.extend(chunk)
            except OSError:
                pass
            finally:
                try:
                    stream.close()
                except OSError:
                    pass

        writer = threading.Thread(target=write_stdin, daemon=True)
        out_reader = threading.Thread(target=read_stream, args=(process.stdout, stdout_buf), daemon=True)
        err_reader = threading.Thread(target=read_stream, args=(process.stderr, stderr_buf), daemon=True)
        writer.start()
        out_reader.start()
        err_reader.start()

        deadline = time.monotonic() + self.limits.wall_time_seconds
        try:
            while True:
                if output_exceeded.is_set():
                    raise SandboxExecutionError("sandbox exceeded its combined output limit")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SandboxExecutionError("sandbox exceeded its wall-clock timeout")
                try:
                    return_code = process.wait(timeout=min(remaining, 0.05))
                    break
                except subprocess.TimeoutExpired:
                    continue
            for thread in (writer, out_reader, err_reader):
                thread.join(timeout=max(0.1, deadline - time.monotonic()))
            if output_exceeded.is_set():
                raise SandboxExecutionError("sandbox exceeded its combined output limit")
        except Exception:
            if process.poll() is None:
                try:
                    process.kill()
                except OSError:
                    pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            for thread in (writer, out_reader, err_reader):
                thread.join(timeout=0.5)
            self._cleanup_container(docker, cidfile)
            raise

        stdout = bytes(stdout_buf)
        stderr = bytes(stderr_buf)
        if return_code != 0:
            detail = stderr.decode("utf-8", "replace")[:2000]
            raise SandboxExecutionError(f"sandbox process exited with status {return_code}: {detail}")
        try:
            result = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SandboxExecutionError("sandbox returned malformed JSON") from exc
        if not isinstance(result, dict) or not isinstance(result.get("ok"), bool):
            raise SandboxExecutionError("sandbox returned an invalid result contract")
        return result
