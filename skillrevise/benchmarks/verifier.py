from __future__ import annotations

import os
import shlex
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from skillrevise.core.env import set_env_with_legacy
from skillrevise.core.models import TaskSpec


_VERIFIER_ENV_ALLOWLIST = {
    "CONDA_DEFAULT_ENV",
    "CONDA_PREFIX",
    "HOME",
    "LANG",
    "LOGNAME",
    "PATH",
    "PYTHONPATH",
    "REQUESTS_CA_BUNDLE",
    "SHELL",
    "SSL_CERT_FILE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "TZ",
    "USER",
    "VIRTUAL_ENV",
}
_PROCESS_TERMINATION_GRACE_SECONDS = 1.0
_PROCESS_KILL_GRACE_SECONDS = 1.0


@dataclass
class VerifierResult:
    success: bool
    summary: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class Verifier(Protocol):
    def verify(self, workspace: Path, task: TaskSpec) -> VerifierResult:
        """Return a deterministic verification result for one task execution."""


class CommandVerifier:
    def __init__(
        self,
        command: str | list[str] | tuple[str, ...] | None = None,
        *,
        timeout_seconds: int = 600,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.timeout_seconds = timeout_seconds
        self.env = env or {}

    def verify(self, workspace: Path, task: TaskSpec) -> VerifierResult:
        command = self.command or task.metadata.get("verifier_command")
        if not command:
            return VerifierResult(
                success=False,
                summary="No verifier command configured.",
                exit_code=-1,
            )

        argv = shlex.split(command) if isinstance(command, str) else list(command)
        # Verifiers are untrusted task-side programs.  Do not expose provider
        # credentials or unrelated host secrets through the inherited process
        # environment; callers may explicitly add required non-secret values.
        env = {
            key: value
            for key, value in os.environ.items()
            if key in _VERIFIER_ENV_ALLOWLIST or key.startswith("LC_")
        }
        env.update(self.env)
        set_env_with_legacy(env, "SKILL_REVISE_TASK_ID", task.task_id)
        set_env_with_legacy(env, "SKILL_REVISE_WORKSPACE", str(workspace))

        timeout_seconds = int(task.metadata.get("timeout_seconds", self.timeout_seconds))
        try:
            completed = _run_external_command(
                argv,
                cwd=workspace,
                env=env,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            return VerifierResult(
                success=False,
                summary=f"Verifier timed out after {timeout_seconds} seconds.",
                exit_code=124,
                stdout=_coerce_timeout_output(exc.stdout),
                stderr=_coerce_timeout_output(exc.stderr),
                metadata={
                    "timed_out": True,
                    "timeout_seconds": timeout_seconds,
                    "return_code": 124,
                },
            )
        summary = completed.stdout.strip().splitlines()[-1] if completed.stdout.strip() else "Verifier finished."
        return VerifierResult(
            success=completed.returncode == 0,
            summary=summary,
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            metadata={"timed_out": False, "return_code": completed.returncode},
        )


def _coerce_timeout_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _run_external_command(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """Run one verifier and tear down its process group on timeout."""

    popen_kwargs: dict[str, Any] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **popen_kwargs,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = _terminate_timed_out_process(process, exc)
        raise subprocess.TimeoutExpired(
            argv,
            timeout,
            output=stdout,
            stderr=stderr,
        ) from exc
    return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def _terminate_timed_out_process(
    process: subprocess.Popen,
    exc: subprocess.TimeoutExpired,
) -> tuple[str | bytes | None, str | bytes | None]:
    stdout = exc.output
    stderr = exc.stderr
    _signal_process_tree(process, force=False)
    try:
        final_stdout, final_stderr = process.communicate(
            timeout=_PROCESS_TERMINATION_GRACE_SECONDS
        )
    except subprocess.TimeoutExpired as term_exc:
        stdout = _prefer_timeout_output(term_exc.output, stdout)
        stderr = _prefer_timeout_output(term_exc.stderr, stderr)
        _signal_process_tree(process, force=True)
        try:
            final_stdout, final_stderr = process.communicate(
                timeout=_PROCESS_KILL_GRACE_SECONDS
            )
        except subprocess.TimeoutExpired as kill_exc:
            stdout = _prefer_timeout_output(kill_exc.output, stdout)
            stderr = _prefer_timeout_output(kill_exc.stderr, stderr)
            return stdout, stderr
    else:
        _signal_process_tree(process, force=True)
    stdout = _prefer_timeout_output(final_stdout, stdout)
    stderr = _prefer_timeout_output(final_stderr, stderr)
    return stdout, stderr


def _signal_process_tree(process: subprocess.Popen, *, force: bool) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    try:
        if force:
            process.kill()
        else:
            process.terminate()
    except OSError:
        pass


def _prefer_timeout_output(
    current: str | bytes | None,
    previous: str | bytes | None,
) -> str | bytes | None:
    return previous if current in {None, "", b""} else current
