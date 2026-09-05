from __future__ import annotations

import json
import hashlib
import math
import os
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from skillrevise.core.agents import AgentAdapter
from skillrevise.core.artifacts import ArtifactStore
from skillrevise.core.env import env_flag_enabled, get_env, set_env_with_legacy
from skillrevise.core.models import ExecutionTrace, Skill, TaskSpec, TrajectoryEvent
from skillrevise.benchmarks.verifier import CommandVerifier, Verifier, VerifierResult


_PROXY_ENV_KEYS = {
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
}
_SELF_VERIFICATION_SCHEMA = "skillrevise.self-verification.v1"
_PROCESS_TERMINATION_GRACE_SECONDS = 1.0
_PROCESS_KILL_GRACE_SECONDS = 1.0


@dataclass
class HarnessExecution:
    status: str
    tokens: int
    tool_calls: int
    steps: int
    latency_seconds: float
    outcome_summary: str
    events: list[TrajectoryEvent] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    return_code: int | None = None


class AgentHarness(Protocol):
    def execute(
        self,
        task: TaskSpec,
        workspace: Path,
        skill_path: Path | None,
        run_dir: Path,
    ) -> HarnessExecution:
        """Execute one task inside a prepared workspace."""


class CommandAgentHarness:
    """Runs an external harness command and optionally consumes a JSON trace file.

    The external process can read these environment variables:
    - SKILL_REVISE_TASK_ID
    - SKILL_REVISE_WORKSPACE
    - SKILL_REVISE_SKILL_PATH
    - SKILL_REVISE_TRACE_PATH
    - SKILL_REVISE_INSTRUCTION
    """

    def __init__(
        self,
        command: str | list[str] | tuple[str, ...],
        *,
        timeout_seconds: int = 3_600,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.timeout_seconds = timeout_seconds
        self.env = env or {}

    def execute(
        self,
        task: TaskSpec,
        workspace: Path,
        skill_path: Path | None,
        run_dir: Path,
    ) -> HarnessExecution:
        trace_path = run_dir / "harness_trace.json"
        argv = shlex.split(self.command) if isinstance(self.command, str) else list(self.command)
        env = os.environ.copy()
        env.update(self.env)
        if _bypass_proxy_enabled(env):
            env = _without_proxy_env(env)
        set_env_with_legacy(env, "SKILL_REVISE_TASK_ID", task.task_id)
        set_env_with_legacy(env, "SKILL_REVISE_WORKSPACE", str(workspace))
        set_env_with_legacy(env, "SKILL_REVISE_TRACE_PATH", str(trace_path))
        set_env_with_legacy(env, "SKILL_REVISE_INSTRUCTION", task.instruction)
        set_env_with_legacy(env, "SKILL_REVISE_SKILL_PATH", "" if skill_path is None else str(skill_path))
        timeout_seconds = int(task.metadata.get("timeout_seconds", self.timeout_seconds))
        if timeout_seconds <= 0:
            raise ValueError("Task timeout_seconds must be a positive integer.")
        timeout_grace_seconds = int(get_env(env, "SKILL_REVISE_TIMEOUT_GRACE_SECONDS", "900") or "900")
        outer_timeout_extra_seconds = int(
            get_env(env, "SKILL_REVISE_OUTER_TIMEOUT_EXTRA_SECONDS", "300") or "300"
        )
        if timeout_grace_seconds < 0 or outer_timeout_extra_seconds < 0:
            raise ValueError("Harness timeout grace values must be non-negative integers.")
        # Task metadata (including an explicit CLI override) is authoritative.
        set_env_with_legacy(env, "SKILL_REVISE_TIMEOUT", str(timeout_seconds))
        outer_timeout = timeout_seconds + timeout_grace_seconds + outer_timeout_extra_seconds

        start = time.perf_counter()
        timed_out = False
        stdout = ""
        stderr = ""
        returncode = 0
        try:
            completed = _run_external_command(
                argv,
                cwd=workspace,
                env=env,
                timeout=outer_timeout,
            )
            stdout = completed.stdout
            stderr = completed.stderr
            returncode = completed.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = _coerce_timeout_output(exc.stdout)
            stderr = _coerce_timeout_output(exc.stderr)
            returncode = 124
        latency = round(time.perf_counter() - start, 4)

        trace_payload: dict[str, Any] = {}
        trace_file_error: str | None = None
        trace_ignored_after_timeout = timed_out and trace_path.exists()
        if trace_path.exists() and not timed_out:
            try:
                parsed_trace = json.loads(trace_path.read_text())
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                trace_file_error = f"Harness trace could not be parsed: {type(exc).__name__}."
            else:
                if isinstance(parsed_trace, dict):
                    trace_payload = parsed_trace
                else:
                    trace_file_error = "Harness trace must be a JSON object."

        events: list[TrajectoryEvent] = []
        metadata: dict[str, Any] = {}
        outcome_summary: str | None = None
        tokens = 0
        tool_calls = 0
        steps = 0
        if trace_file_error is None:
            try:
                events = self._coerce_events(trace_payload.get("events", []))
                raw_outcome_summary = trace_payload.get("outcome_summary")
                if raw_outcome_summary is not None and not isinstance(raw_outcome_summary, str):
                    raise ValueError("Harness trace outcome_summary must be a string.")
                outcome_summary = raw_outcome_summary
                raw_metadata = trace_payload.get("metadata", {})
                if not isinstance(raw_metadata, dict):
                    raise ValueError("Harness trace metadata must be a JSON object.")
                metadata = dict(raw_metadata)
                metadata.pop("provider_reported_latency_seconds", None)
                if "self_verification" in trace_payload:
                    metadata["self_verification"] = trace_payload["self_verification"]
                tokens = _nonnegative_int(trace_payload.get("tokens", 0), field="tokens")
                tool_calls = _nonnegative_int(trace_payload.get("tool_calls", 0), field="tool_calls")
                steps = _nonnegative_int(trace_payload.get("steps", len(events)), field="steps")
                if "latency_seconds" in trace_payload:
                    metadata["provider_reported_latency_seconds"] = _nonnegative_finite_number(
                        trace_payload["latency_seconds"],
                        field="latency_seconds",
                    )
            except (TypeError, ValueError, OverflowError) as exc:
                trace_file_error = f"Harness trace fields are invalid: {type(exc).__name__}."
                trace_payload = {}
                events = []
                metadata = {}
                outcome_summary = None
                tokens = 0
                tool_calls = 0
                steps = 0

        if trace_file_error is not None:
            outcome_summary = trace_file_error
        elif not outcome_summary:
            if timed_out:
                output_tail = _last_nonempty_line(stdout) or _last_nonempty_line(stderr)
                outcome_summary = f"Harness timed out after {outer_timeout} seconds."
                if output_tail:
                    outcome_summary += f" Last output: {output_tail}"
            else:
                outcome_summary = _last_nonempty_line(stdout) or "Harness finished."
        status, status_error = _derive_harness_status(
            return_code=returncode,
            timed_out=timed_out,
            reported_status=trace_payload.get("status"),
            reported_success=trace_payload.get("success"),
        )
        if trace_file_error is not None:
            status = "failure"
            status_error = trace_file_error
        metadata.update(
            {
                "harness_return_code": returncode,
                "harness_reported_status": trace_payload.get("status"),
                "harness_reported_success": trace_payload.get("success"),
                "task_timeout_seconds": timeout_seconds,
                "timeout_grace_seconds": timeout_grace_seconds,
                "outer_timeout_extra_seconds": outer_timeout_extra_seconds,
                "outer_timeout_seconds": outer_timeout,
            }
        )
        if trace_ignored_after_timeout:
            metadata["harness_trace_ignored_after_timeout"] = True
        if status_error:
            metadata["harness_trace_status_error"] = status_error
        if timed_out:
            metadata["timed_out"] = True

        return HarnessExecution(
            status=status,
            tokens=tokens,
            tool_calls=tool_calls,
            steps=steps,
            latency_seconds=latency,
            outcome_summary=outcome_summary,
            events=events,
            metadata=metadata,
            stdout=stdout,
            stderr=stderr,
            return_code=returncode,
        )

    def _coerce_events(self, payload: Any) -> list[TrajectoryEvent]:
        if not isinstance(payload, list):
            raise ValueError("Harness trace events must be a JSON list.")
        events: list[TrajectoryEvent] = []
        for index, item in enumerate(payload, start=1):
            if not isinstance(item, dict):
                raise ValueError("Each harness trace event must be a JSON object.")
            events.append(
                TrajectoryEvent(
                    step_index=int(item.get("step_index", index)),
                    kind=str(item.get("kind", "event")),
                    summary=str(item.get("summary", "")),
                    evidence=str(item.get("evidence", "")),
                    metadata=dict(item.get("metadata", {})),
                )
            )
        return events


def _derive_harness_status(
    *,
    return_code: int,
    timed_out: bool,
    reported_status: Any,
    reported_success: Any,
) -> tuple[str, str | None]:
    if timed_out:
        return "timeout", None
    if return_code != 0:
        return "failure", None

    normalized_status: str | None = None
    if reported_status is not None:
        if not isinstance(reported_status, str):
            return "failure", "status must be a string"
        normalized_status = {
            "success": "success",
            "succeeded": "success",
            "passed": "success",
            "failure": "failure",
            "failed": "failure",
            "error": "failure",
            "timeout": "timeout",
        }.get(reported_status.strip().lower())
        if normalized_status is None:
            return "failure", f"unsupported status {reported_status!r}"

    if reported_success is not None and not isinstance(reported_success, bool):
        return "failure", "success must be a boolean"
    if normalized_status in {"failure", "timeout"} or reported_success is False:
        return normalized_status if normalized_status in {"failure", "timeout"} else "failure", None
    return normalized_status or "success", None


def _bypass_proxy_enabled(env: dict[str, str]) -> bool:
    return env_flag_enabled(env, "SKILL_REVISE_BYPASS_PROXY") or env_flag_enabled(env, "SKILL_REVISE_NO_PROXY")


def _without_proxy_env(env: dict[str, str]) -> dict[str, str]:
    cleaned = {key: value for key, value in env.items() if key not in _PROXY_ENV_KEYS}
    set_env_with_legacy(cleaned, "SKILL_REVISE_BYPASS_PROXY", "1")
    return cleaned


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
    """Run one harness command and tear down its process group on timeout."""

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
        # The group may still contain descendants after the leader exits on TERM.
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


def _last_nonempty_line(value: str) -> str:
    for line in reversed(value.strip().splitlines()):
        if line.strip():
            return line.strip()
    return ""


def _nonnegative_int(value: Any, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"Harness trace {field} must be a non-negative integer.")
    return value


def _nonnegative_finite_number(value: Any, *, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Harness trace {field} must be a non-negative finite number.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Harness trace {field} must be a non-negative finite number.")
    return number


class SkillsBenchAgentAdapter(AgentAdapter):
    """Real benchmark adapter shell.

    This class handles workspace materialization, optional skill injection, external harness
    execution, deterministic verification, and artifact writing.
    """

    def __init__(
        self,
        *,
        harness: AgentHarness,
        artifact_store: ArtifactStore | None = None,
        verifier: Verifier | None = None,
        copy_workspace: bool = True,
        disable_verifier: bool = False,
    ) -> None:
        self.harness = harness
        self.artifact_store = artifact_store
        self.verifier = verifier
        self.copy_workspace = copy_workspace
        self.disable_verifier = disable_verifier

    def run(self, task: TaskSpec, skill: Skill | None) -> ExecutionTrace:
        label = "no-skill" if skill is None else skill.version
        run_dir = self._create_run_dir(task, label)
        workspace, workspace_commit = self._prepare_workspace(task, run_dir)
        if self.artifact_store:
            self.artifact_store.write_task(task, run_dir)
        skill_path = None
        if skill is not None and self.artifact_store is not None:
            skill_path = self.artifact_store.write_skill(skill, run_dir)
        elif skill is not None:
            skill_path = run_dir / f"skill_{skill.version}.md"
            skill_path.write_text(skill.as_markdown())

        protected_assets_before = self._protected_verifier_asset_receipt(task, workspace)
        execution = self.harness.execute(task, workspace, skill_path, run_dir)
        protected_assets_after = self._protected_verifier_asset_receipt(task, workspace)
        verifier_assets_intact = protected_assets_before == protected_assets_after
        verifier_assets_valid = (
            protected_assets_before is None
            or bool(protected_assets_before.get("valid"))
        )
        verifier_asset_error = None
        if not verifier_assets_valid:
            verifier_asset_error = "Protected verifier assets were missing or invalid before execution."
        elif not verifier_assets_intact:
            verifier_asset_error = "Protected verifier assets changed during agent execution."

        self_verification = (
            self._validated_self_verification_receipt(task, execution)
            if verifier_asset_error is None
            else None
        )
        verification_source: str
        if verifier_asset_error is not None:
            verification_source = "verifier_asset_integrity"
            verifier_result = self._missing_verifier_result(verifier_asset_error)
        elif self.disable_verifier and self_verification is not None:
            verification_source = "harness_self_verification"
            verifier_result = self._verifier_result_from_receipt(self_verification)
        elif self.disable_verifier:
            verification_source = "missing"
            verifier_result = self._missing_verifier_result(
                "Independent verification was disabled, but the harness did not provide a validated "
                "self-verification receipt."
            )
        else:
            verifier = self.verifier or self._build_verifier(task)
            if verifier is not None:
                verification_source = "independent"
                verifier_result = verifier.verify(workspace, task)
            elif self_verification is not None:
                verification_source = "harness_self_verification"
                verifier_result = self._verifier_result_from_receipt(self_verification)
            else:
                verification_source = "missing"
                verifier_result = self._missing_verifier_result(
                    "No verifier configured and the harness did not provide a validated "
                    "self-verification receipt."
                )
        verifier_result.metadata.setdefault("source", verification_source)

        events = list(execution.events)
        events.append(
            TrajectoryEvent(
                step_index=len(events) + 1,
                kind="verifier",
                summary=verifier_result.summary,
                evidence=verifier_result.stderr.strip(),
                metadata={
                    "exit_code": verifier_result.exit_code,
                    "source": verification_source,
                },
            )
        )

        harness_return_code = execution.return_code
        if harness_return_code is None:
            value = execution.metadata.get("harness_return_code")
            harness_return_code = value if isinstance(value, int) and not isinstance(value, bool) else None
        verifier_timed_out = bool(verifier_result.metadata.get("timed_out"))
        harness_trace_valid = not bool(execution.metadata.get("harness_trace_status_error"))
        harness_timed_out = bool(execution.metadata.get("timed_out")) or execution.status == "timeout"
        verifier_reward, verifier_reward_valid = _authoritative_verifier_reward(verifier_result)
        success = execution.status == "success" and verifier_result.success and verifier_reward_valid
        if execution.status != "success":
            status = execution.status
        else:
            status = "success" if success else "failure"
        outcome_summary = execution.outcome_summary if execution.status != "success" else verifier_result.summary
        evaluation_valid = (
            verification_source != "missing"
            and not verifier_timed_out
            and harness_trace_valid
            and not harness_timed_out
            and harness_return_code in (None, 0)
            and verifier_reward_valid
            and verifier_asset_error is None
        )

        execution_metadata = {
            key: value
            for key, value in execution.metadata.items()
            if key
            in {
                "timed_out",
                "outer_timeout_seconds",
                "task_timeout_seconds",
                "timeout_grace_seconds",
                "outer_timeout_extra_seconds",
                "harness_trace_status_error",
                "harness_trace_ignored_after_timeout",
                "harness_reported_status",
                "harness_reported_success",
                "harness_return_code",
                "provider",
                "model",
                "executor",
                "executor_model",
                "harness_version",
                "provider_reported_latency_seconds",
            }
        }
        authoritative_reward = verifier_reward if execution.status == "success" else 0.0

        trace = ExecutionTrace(
            run_id=run_dir.name,
            task_id=task.task_id,
            skill_version=None if skill is None else skill.version,
            success=success,
            status=status,
            started_at=run_dir.name.split("-")[0] if "-" in run_dir.name else run_dir.name,
            ended_at=run_dir.name.split("-")[0] if "-" in run_dir.name else run_dir.name,
            tokens=execution.tokens,
            tool_calls=execution.tool_calls,
            steps=execution.steps,
            latency_seconds=execution.latency_seconds,
            outcome_summary=outcome_summary,
            events=events,
            metadata={
                **execution_metadata,
                "workspace": _artifact_path_label(workspace, run_dir),
                "workspace_commit": workspace_commit,
                "harness_stdout_path": "harness_stdout.txt",
                "harness_stderr_path": "harness_stderr.txt",
                "harness_return_code": harness_return_code,
                "verification_source": verification_source,
                "reward": authoritative_reward,
                "reward_source": verification_source,
                "evaluation_valid": evaluation_valid,
                "evaluation_retryable": (
                    verifier_timed_out
                    or harness_timed_out
                    or not harness_trace_valid
                    or harness_return_code not in (None, 0)
                ),
                "protected_verifier_assets": None
                if protected_assets_before is None
                else protected_assets_before.get("paths", []),
                "verifier_assets_intact": verifier_asset_error is None,
                "verifier": {
                    "exit_code": verifier_result.exit_code,
                    "success": verifier_result.success,
                    "metadata": verifier_result.metadata,
                },
            },
        )

        if self.artifact_store:
            self.artifact_store.write_text("harness_stdout.txt", execution.stdout, run_dir)
            self.artifact_store.write_text("harness_stderr.txt", execution.stderr, run_dir)
            self.artifact_store.write_json(
                "verifier_result.json",
                {
                    "success": verifier_result.success,
                    "summary": verifier_result.summary,
                    "exit_code": verifier_result.exit_code,
                    "stdout": verifier_result.stdout,
                    "stderr": verifier_result.stderr,
                    "metadata": verifier_result.metadata,
                },
                run_dir,
            )
            self.artifact_store.write_trace(trace, run_dir)
        return trace

    def _create_run_dir(self, task: TaskSpec, label: str) -> Path:
        if self.artifact_store is not None:
            return self.artifact_store.start_run(task.task_id, label)
        safe_task_id = task.task_id.replace("/", "-").replace("\\", "-")
        return Path(tempfile.mkdtemp(prefix=f"{safe_task_id}-{label}-"))

    def _prepare_workspace(self, task: TaskSpec, run_dir: Path) -> tuple[Path, str | None]:
        source_path = self._resolve_repo_path(task)
        workspace = run_dir / "workspace"
        if source_path is None:
            if task.metadata.get("commit"):
                raise RuntimeError("Task requests a commit but has no repository path.")
            workspace.mkdir(parents=True, exist_ok=True)
            return workspace, None

        commit = task.metadata.get("commit")
        expected_commit: str | None = None
        if commit:
            if not (source_path / ".git").exists():
                raise RuntimeError(f"Task requests commit {commit!r}, but the source is not a Git repository.")
            expected_commit = self._git_commit(source_path, str(commit))

        if self.copy_workspace:
            if expected_commit is not None:
                self._clone_pinned_workspace(source_path, workspace, expected_commit, requested=str(commit))
            else:
                # Never copy Git control files into a temporary workspace.  In
                # particular, a linked worktree stores `.git` as a pointer back
                # into the source repository, so operating on the copy could
                # mutate the source checkout's HEAD metadata.
                shutil.copytree(
                    source_path,
                    workspace,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(
                        ".git", "__pycache__", ".pytest_cache", ".mypy_cache"
                    ),
                )
        else:
            workspace = source_path

        if not commit:
            return workspace, None
        assert expected_commit is not None

        actual_commit = self._git_commit(workspace, "HEAD")
        if actual_commit != expected_commit:
            mode = "copy_workspace=False; refusing to modify the source checkout" if not self.copy_workspace else "checkout"
            raise RuntimeError(
                f"Workspace commit mismatch after {mode}: requested {expected_commit}, actual {actual_commit}."
            )
        dirty = self._git_status(workspace)
        if dirty:
            raise RuntimeError(
                "Pinned Git workspace is not clean after materialization; refusing to evaluate a "
                "commit with modified or untracked files."
            )
        return workspace, actual_commit

    def _clone_pinned_workspace(
        self,
        source: Path,
        workspace: Path,
        expected_commit: str,
        *,
        requested: str,
    ) -> None:
        """Create independent Git metadata before checking out a pinned commit."""

        try:
            subprocess.run(
                ["git", "clone", "--quiet", "--no-checkout", "--no-hardlinks", str(source), str(workspace)],
                capture_output=True,
                text=True,
                check=True,
            )
            subprocess.run(
                ["git", "checkout", "--detach", expected_commit],
                cwd=workspace,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "Git materialization failed").strip()
            raise RuntimeError(f"Could not materialize requested commit {requested!r}: {detail}") from exc

    def _resolve_repo_path(self, task: TaskSpec) -> Path | None:
        candidate = task.metadata.get("repo_path") or task.context.get("repo_path")
        if not candidate:
            return None
        return Path(candidate).resolve()

    def _build_verifier(self, task: TaskSpec) -> Verifier | None:
        protocol = task.metadata.get("verifier_protocol")
        if protocol == "harbor-reward-file":
            return None
        if protocol == "command-exit-code" and task.metadata.get("verifier_command"):
            return CommandVerifier()
        return None

    def _protected_verifier_asset_receipt(
        self,
        task: TaskSpec,
        workspace: Path,
    ) -> dict[str, Any] | None:
        configured = task.metadata.get("protected_verifier_paths")
        if configured is None:
            protocol = task.metadata.get("verifier_protocol")
            command = str(task.metadata.get("verifier_command") or "")
            paths = ["tests"] if protocol == "harbor-reward-file" or "tests/" in command else []
        else:
            if not isinstance(configured, list) or not all(isinstance(item, str) for item in configured):
                raise ValueError("metadata.protected_verifier_paths must be a list of relative paths.")
            paths = list(configured)
        if not paths:
            return None

        digest = hashlib.sha256()
        normalized_paths: list[str] = []
        resolved_workspace = workspace.resolve()
        for raw_path in sorted(set(paths)):
            relative = Path(raw_path)
            if relative.is_absolute() or not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
                raise ValueError(f"Unsafe protected verifier path: {raw_path!r}")
            raw_target = workspace / relative
            if raw_target.is_symlink():
                return {"valid": False, "paths": normalized_paths, "sha256": None}
            target = raw_target.resolve()
            try:
                target.relative_to(resolved_workspace)
            except ValueError as exc:
                raise ValueError(f"Protected verifier path escapes workspace: {raw_path!r}") from exc
            normalized = relative.as_posix()
            normalized_paths.append(normalized)
            if not target.exists():
                return {"valid": False, "paths": normalized_paths, "sha256": None}
            candidates = [target] if target.is_file() else sorted(target.rglob("*"))
            for candidate in candidates:
                relative_to_protected = candidate.relative_to(target) if candidate != target else Path()
                if _is_generated_verifier_cache_path(relative_to_protected):
                    continue
                if candidate.is_symlink():
                    return {"valid": False, "paths": normalized_paths, "sha256": None}
                rel = candidate.relative_to(resolved_workspace).as_posix().encode("utf-8")
                digest.update(len(rel).to_bytes(8, "big"))
                digest.update(rel)
                digest.update((candidate.stat().st_mode & 0o777).to_bytes(4, "big"))
                if candidate.is_file():
                    content = candidate.read_bytes()
                    digest.update(len(content).to_bytes(8, "big"))
                    digest.update(content)
        return {"valid": True, "paths": normalized_paths, "sha256": digest.hexdigest()}

    def _git_commit(self, workspace: Path, revision: str) -> str:
        try:
            completed = subprocess.run(
                ["git", "rev-parse", f"{revision}^{{commit}}"],
                cwd=workspace,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "git rev-parse failed").strip()
            raise RuntimeError(f"Could not resolve Git revision {revision!r}: {detail}") from exc
        return completed.stdout.strip()

    def _git_status(self, workspace: Path) -> str:
        try:
            completed = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=all"],
                cwd=workspace,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "git status failed").strip()
            raise RuntimeError(f"Could not inspect materialized Git workspace: {detail}") from exc
        return completed.stdout.strip()

    def _validated_self_verification_receipt(
        self,
        task: TaskSpec,
        execution: HarnessExecution,
    ) -> dict[str, Any] | None:
        receipt = execution.metadata.get("self_verification")
        if not isinstance(receipt, dict):
            return None
        if receipt.get("schema_version") != _SELF_VERIFICATION_SCHEMA:
            return None
        if receipt.get("validated") is not True:
            return None
        if receipt.get("task_id") != task.task_id:
            return None
        success = receipt.get("success")
        exit_code = receipt.get("exit_code")
        if not isinstance(success, bool):
            return None
        if not isinstance(exit_code, int) or isinstance(exit_code, bool):
            return None
        if success != (exit_code == 0):
            return None
        summary = receipt.get("summary")
        verifier = receipt.get("verifier")
        if not isinstance(summary, str) or not summary.strip():
            return None
        if not isinstance(verifier, str) or not verifier.strip():
            return None
        reward = receipt.get("reward")
        if reward is not None:
            try:
                reward_value = _nonnegative_finite_number(reward, field="self_verification.reward")
            except ValueError:
                return None
            if reward_value > 1.0:
                return None
        return {
            "schema_version": _SELF_VERIFICATION_SCHEMA,
            "validated": True,
            "task_id": task.task_id,
            "success": success,
            "exit_code": exit_code,
            "summary": summary.strip(),
            "verifier": verifier.strip(),
            "reward": reward,
        }

    @staticmethod
    def _verifier_result_from_receipt(receipt: dict[str, Any]) -> VerifierResult:
        metadata: dict[str, Any] = {
            "source": "harness_self_verification",
            "schema_version": receipt["schema_version"],
            "verifier": receipt["verifier"],
            "validated": True,
        }
        if receipt.get("reward") is not None:
            metadata["reward"] = receipt["reward"]
        return VerifierResult(
            success=receipt["success"],
            summary=receipt["summary"],
            exit_code=receipt["exit_code"],
            metadata=metadata,
        )

    @staticmethod
    def _missing_verifier_result(summary: str) -> VerifierResult:
        return VerifierResult(
            success=False,
            summary=summary,
            exit_code=-1,
            metadata={"source": "missing", "validated": False},
        )


def _authoritative_verifier_reward(result: VerifierResult) -> tuple[float, bool]:
    raw = result.metadata.get("reward")
    if raw is None:
        return (1.0 if result.success else 0.0), True
    try:
        reward = _nonnegative_finite_number(raw, field="verifier reward")
    except ValueError:
        return 0.0, False
    if reward > 1.0:
        return 0.0, False
    if result.success and reward <= 0.0:
        return 0.0, False
    if not result.success and reward >= 1.0:
        return 0.0, False
    return reward, True


def _is_generated_verifier_cache_path(path: Path) -> bool:
    return bool(
        {"__pycache__", ".pytest_cache", ".mypy_cache"} & set(path.parts)
        or path.suffix in {".pyc", ".pyo"}
    )


def _artifact_path_label(path: Path, run_dir: Path) -> str:
    try:
        return path.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return path.name
