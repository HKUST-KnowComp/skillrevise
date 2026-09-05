from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Protocol

from skillrevise.core.env import env_flag_enabled, set_env_with_legacy


PROXY_ENV_KEYS = {
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
}
_PROCESS_TERMINATION_GRACE_SECONDS = 1.0
_PROCESS_KILL_GRACE_SECONDS = 1.0


@dataclass
class LLMResponse:
    text: str
    latency_seconds: float
    metadata: dict[str, object] = field(default_factory=dict)


class LLMClient(Protocol):
    def complete(self, prompt: str, *, purpose: str) -> LLMResponse:
        """Return a completion for one SkillRevise prompt."""


class CommandLLMClient:
    """Runs an external LLM command that reads the prompt from stdin.

    This keeps SkillRevise independent from OpenAI, Anthropic, local models, or any
    specific SDK. The command should write the final model response to stdout.
    """

    def __init__(
        self,
        command: str | list[str] | tuple[str, ...],
        *,
        timeout_seconds: int = 600,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.timeout_seconds = timeout_seconds
        self.env = env or {}

    def complete(self, prompt: str, *, purpose: str) -> LLMResponse:
        argv = shlex.split(self.command) if isinstance(self.command, str) else list(self.command)
        env = os.environ.copy()
        env.update(self.env)
        if _bypass_proxy_enabled(env):
            env = _without_proxy_env(env)
        set_env_with_legacy(env, "SKILL_REVISE_REVISION_LLM_PURPOSE", purpose)

        started = time.perf_counter()
        completed = _run_external_command(
            argv,
            input_text=prompt,
            env=env,
            timeout=self.timeout_seconds,
        )
        latency = round(time.perf_counter() - started, 4)
        if completed.returncode != 0:
            raise RuntimeError(
                f"LLM command failed for {purpose} with exit code {completed.returncode}. "
                "Inspect the external command's own logs for details."
            )
        return LLMResponse(
            text=completed.stdout.strip(),
            latency_seconds=latency,
            metadata={
                "command": os.path.basename(argv[0]),
                "purpose": purpose,
                "stderr_present": bool(completed.stderr.strip()),
                "stderr_characters": len(completed.stderr),
            },
        )


class StaticLLMClient:
    """Deterministic test double for LLM-backed components."""

    def __init__(self, responses: list[str] | tuple[str, ...]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, str]] = []

    def complete(self, prompt: str, *, purpose: str) -> LLMResponse:
        self.calls.append({"purpose": purpose, "prompt": prompt})
        if not self.responses:
            raise RuntimeError(f"No static LLM response left for {purpose}")
        return LLMResponse(text=self.responses.pop(0), latency_seconds=0.0, metadata={"purpose": purpose})


def _bypass_proxy_enabled(env: dict[str, str]) -> bool:
    return env_flag_enabled(env, "SKILL_REVISE_BYPASS_PROXY") or env_flag_enabled(env, "SKILL_REVISE_NO_PROXY")


def _without_proxy_env(env: dict[str, str]) -> dict[str, str]:
    cleaned = {key: value for key, value in env.items() if key not in PROXY_ENV_KEYS}
    set_env_with_legacy(cleaned, "SKILL_REVISE_BYPASS_PROXY", "1")
    return cleaned


def _run_external_command(
    argv: list[str],
    *,
    input_text: str,
    env: dict[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """Run one provider wrapper and tear down its process group on timeout."""

    popen_kwargs: dict[str, object] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    process = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        **popen_kwargs,
    )
    try:
        stdout, stderr = process.communicate(input=input_text, timeout=timeout)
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
