from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from skillrevise.core.agents import MockAgentAdapter
from skillrevise.core.env import get_env
from skillrevise.benchmarks.alfworld import ALFWorldTaskLoader
from skillrevise.method.authoring import (
    FileSkillAuthor,
    LLMSkillAuthor,
    NaiveSkillAuthoringPromptBuilder,
    PriorGuidedSkillAuthor,
    SkillCreatorPromptBuilder,
    SkillAuthoringPromptBuilder,
    TemplateSkillAuthor,
)
from skillrevise.core.artifacts import ArtifactStore
from skillrevise.method.diagnosis import HeuristicDiagnoser, LLMDiagnoser, NoOpDiagnoser
from skillrevise.core.io import (
    load_tasks,
    require_unique_task_ids,
    to_jsonable,
    to_public_jsonable,
    write_public_json,
)
from skillrevise.llm import CommandLLMClient
from skillrevise.llm.command import public_config_receipt
from skillrevise.core.loop import HarnessLoop
from skillrevise.core.controls import UnstructuredRepeatedRevisionLoop
from skillrevise.core.metrics import UTILITY_PRESETS, trace_outcome_score, utility_weights_for_preset
from skillrevise.core.models import ExecutionTrace, TrajectoryEvent
from skillrevise.method.principles import (
    ABSORPTION_MODES,
    LLM_ABSORPTION_MODE,
    PrincipleAbsorber,
    PrincipleBank,
    PrincipleRetrievalConfig,
)
from skillrevise.core.reporting import summarize_baseline_runs, summarize_results
from skillrevise.method.revision import (
    REVISION_ABLATIONS,
    FreeFormLLMRevisionEngine,
    HeuristicRevisionEngine,
    LLMRevisionEngine,
    UnstructuredLLMRevisionEngine,
)
from skillrevise.core.runner import PairedRunner
from skillrevise.benchmarks.skilllearnbench import SkillLearnBenchTaskLoader
from skillrevise.benchmarks.skillsbench import SkillsBenchTaskLoader, build_family_index, select_sibling_tasks
from skillrevise.benchmarks.skillsbench_adapter import CommandAgentHarness, SkillsBenchAgentAdapter
from skillrevise.benchmarks.verifier import CommandVerifier

DEFAULT_EXTERNAL_LLM_TIMEOUT_SECONDS = 600
LLM_TIMEOUT_PROCESS_MARGIN_SECONDS = 5


def _filter_tasks(tasks, *, task_ids=None, families=None, limit=None):
    selected = list(tasks)
    if task_ids:
        wanted = set(task_ids)
        selected = [task for task in selected if task.task_id in wanted]
    if families:
        wanted_families = set(families)
        selected = [task for task in selected if task.family in wanted_families]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise SystemExit("No tasks selected after applying --task-id/--family/--limit filters.")
    return selected


def _apply_budget_override(tasks, budget_seconds: int | None):
    if budget_seconds is None:
        return list(tasks)
    updated = []
    for task in tasks:
        metadata = dict(task.metadata)
        metadata["timeout_seconds"] = budget_seconds
        metadata["budget_seconds"] = budget_seconds
        updated.append(replace(task, metadata=metadata))
    return updated


def _uses_paper_component_ablation(args: argparse.Namespace) -> bool:
    return args.experiment_mode == "skillrevise" and (
        args.ablation_condition != "full"
        or args.revision_ablation != "none"
        or args.disable_principle_memory
        or args.diagnosis_mode == "none"
        or args.revision_mode == "llm-freeform"
        or args.principle_limit == 0
    )


def _resolve_utility_weights(args: argparse.Namespace):
    weights = utility_weights_for_preset(args.utility_preset)
    overrides = {
        "alpha": args.utility_alpha,
        "beta": args.utility_beta,
        "gamma": args.utility_gamma,
        "lam": args.utility_lambda,
    }
    for field, value in overrides.items():
        if value is not None:
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"utility weight {field} must be finite and non-negative")
            setattr(weights, field, value)
    return weights


def _validate_numeric_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    positive_integer_fields = {
        "--budget-seconds": args.budget_seconds,
        "--llm-timeout": args.llm_timeout,
        "--principle-rrf-k": args.principle_rrf_k,
    }
    for option, value in positive_integer_fields.items():
        if value is not None and value <= 0:
            parser.error(f"{option} must be > 0")

    nonnegative_integer_fields = {
        "--max-heldout": args.max_heldout,
        "--principle-limit": args.principle_limit,
    }
    for option, value in nonnegative_integer_fields.items():
        if value is not None and value < 0:
            parser.error(f"{option} must be >= 0")

    finite_nonnegative_fields = {
        "--utility-alpha": args.utility_alpha,
        "--utility-beta": args.utility_beta,
        "--utility-gamma": args.utility_gamma,
        "--utility-lambda": args.utility_lambda,
        "--principle-keyword-weight": args.principle_keyword_weight,
        "--principle-semantic-weight": args.principle_semantic_weight,
        "--principle-dense-content-weight": args.principle_dense_content_weight,
    }
    for option, value in finite_nonnegative_fields.items():
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"{option} must be finite and >= 0")
    if (
        args.principle_retrieval == "hybrid-rrf"
        and args.principle_keyword_weight == 0
        and args.principle_semantic_weight == 0
    ):
        parser.error("hybrid-rrf requires at least one positive retrieval weight")


def _resolve_llm_timeout(args: argparse.Namespace) -> int:
    """Give the bundled provider wrapper enough time to complete its own retry budget."""

    explicit = getattr(args, "llm_timeout", None)
    if not _uses_bundled_llm_command(getattr(args, "llm_command", None)):
        return explicit if explicit is not None else DEFAULT_EXTERNAL_LLM_TIMEOUT_SECONDS

    receipt = public_config_receipt()
    if not receipt.get("configured"):
        return explicit if explicit is not None else DEFAULT_EXTERNAL_LLM_TIMEOUT_SECONDS
    request_timeout = int(receipt["timeout_seconds"])
    attempts = int(receipt["retry_attempts"])
    base_delay = float(receipt["retry_base_delay_seconds"])
    retry_delay = base_delay * ((2 ** max(0, attempts - 1)) - 1)
    required = math.ceil(
        request_timeout * attempts + retry_delay + LLM_TIMEOUT_PROCESS_MARGIN_SECONDS
    )
    if explicit is not None and explicit < required:
        raise ValueError(
            f"--llm-timeout={explicit} is shorter than the bundled backend's configured "
            f"worst-case retry budget ({required}s). Increase --llm-timeout or reduce the "
            "backend HTTP timeout/retry settings."
        )
    return explicit if explicit is not None else required


def _apply_ablation_condition(args: argparse.Namespace) -> None:
    condition = getattr(args, "ablation_condition", "full")
    if condition in {"no-principle-memory", "no-principle-memory-no-diagnosis"}:
        args.disable_principle_memory = True
    if condition in {"no-diagnosis", "no-principle-memory-no-diagnosis"}:
        args.diagnosis_mode = "none"


def _experiment_config(args: argparse.Namespace, weights, *, tasks: list[Any] | None = None) -> dict[str, Any]:
    principle_limit = args.principle_limit if args.principle_limit is not None else 4
    task_manifest = getattr(args, "tasks", None)
    principle_bank = getattr(args, "principle_bank", None)
    baseline_run = getattr(args, "baseline_run", None)
    embedding_url = getattr(args, "principle_embedding_url", None) or get_env(
        os.environ, "SKILL_REVISE_PRINCIPLE_EMBEDDING_URL"
    )
    embedding_cache = getattr(args, "principle_embedding_cache", None) or get_env(
        os.environ, "SKILL_REVISE_PRINCIPLE_EMBEDDING_CACHE"
    )
    return {
        "task_manifest": _display_path(task_manifest),
        "task_ids": [task.task_id for task in tasks] if tasks is not None else [],
        "manifest_kind": getattr(args, "manifest_kind", "generic"),
        "adapter_mode": "external-command" if getattr(args, "harness_command", None) else "mock",
        "experiment_mode": getattr(args, "experiment_mode", "skillrevise"),
        "mock_execution": bool(getattr(args, "mock", False)),
        "executor_id": getattr(args, "executor_id", None),
        "harness_argv": _redacted_argv(getattr(args, "harness_command", None)),
        "verifier_argv": _redacted_argv(getattr(args, "verifier_command", None)),
        "llm_argv": _redacted_argv(getattr(args, "llm_command", None)),
        "llm_timeout": getattr(args, "llm_timeout", None),
        "bundled_llm_backend": (
            public_config_receipt()
            if _uses_bundled_llm_command(getattr(args, "llm_command", None))
            else None
        ),
        "evaluation_retry_attempts": _environment_int(
            "SKILL_REVISE_EVALUATION_RETRY_ATTEMPTS", 3
        ),
        "disable_verifier": bool(getattr(args, "disable_verifier", False)),
        "workspace_root": _display_path(getattr(args, "workspace_root", None)),
        "artifacts_root": _display_path(getattr(args, "artifacts_root", None)),
        "ablation_condition": getattr(args, "ablation_condition", "full"),
        "utility_preset": args.utility_preset,
        "utility_weights": {
            "alpha": weights.alpha,
            "beta": weights.beta,
            "gamma": weights.gamma,
            "lambda": weights.lam,
        },
        "max_revisions": args.max_revisions,
        "stop_on_success": bool(getattr(args, "stop_on_success", True)),
        "continue_after_non_improving_revision": getattr(
            args,
            "continue_after_non_improving_revision",
            True,
        ),
        "max_heldout": args.max_heldout,
        "budget_seconds": args.budget_seconds,
        "repeat": args.repeat,
        "author_mode": args.author_mode,
        "authoring_principle_interface": getattr(args, "authoring_principle_interface", "legacy"),
        "diagnosis_mode": args.diagnosis_mode,
        "diagnosis_enabled": args.diagnosis_mode != "none",
        "revision_mode": args.revision_mode,
        "logical_llm_call_contract": {
            "diagnosis_calls_per_diagnosed_round": int(args.diagnosis_mode == "llm"),
            "revision_calls_per_generated_candidate": int(
                args.revision_mode
                in {
                    "llm",
                    "llm-structured",
                    "llm-principle-bank",
                    "llm-freeform",
                    "llm-unstructured",
                }
            ),
            "provider_retries_and_embedding_calls_are_separate": True,
        },
        "unstructured_feedback_contract": (
            {
                "accepted_sources": ["with_skill_verifier_events", "with_skill_outcome_summary"],
                "hidden_oracle_exclusion": "external_harness_responsibility",
            }
            if getattr(args, "experiment_mode", "skillrevise")
            == "unstructured-repeated-revision"
            else None
        ),
        "revision_ablation": getattr(args, "revision_ablation", "none"),
        "revision_removed_mechanism": {
            "none": "none",
            "no-execution-anchors": "execution anchors",
            "no-preserve-ledger": "preserve ledger",
        }.get(getattr(args, "revision_ablation", "none"), "unknown"),
        "principle_memory_enabled": not getattr(args, "disable_principle_memory", False),
        "principle_bank": _display_path(principle_bank),
        "principle_limit": principle_limit,
        "principle_retrieval": getattr(args, "principle_retrieval", "hybrid-rrf"),
        "principle_embedding_model": getattr(args, "principle_embedding_model", "qwen/qwen3-embedding-4b"),
        "principle_embedding_url": _redacted_url(embedding_url),
        "principle_embedding_cache": _display_path(embedding_cache),
        "principle_embedding_backend": get_env(
            os.environ, "SKILL_REVISE_PRINCIPLE_EMBEDDING_BACKEND"
        ),
        "principle_keyword_weight": getattr(args, "principle_keyword_weight", 0.5),
        "principle_semantic_weight": getattr(args, "principle_semantic_weight", 0.5),
        "principle_rrf_k": getattr(args, "principle_rrf_k", 60),
        "principle_dense_content_weight": getattr(args, "principle_dense_content_weight", 0.05),
        "enable_principle_absorption": args.enable_principle_absorption,
        "principle_absorption_mode": getattr(args, "principle_absorption_mode", LLM_ABSORPTION_MODE),
        "principle_bank_output": _display_path(args.principle_bank_output),
        "baseline_only": args.baseline_only,
        "baseline_run": _display_path(baseline_run),
        "strict_llm": args.strict_llm,
        "initial_skill": _display_path(args.initial_skill),
        "llm_provider": get_env(os.environ, "SKILL_REVISE_REVISION_LLM_PROVIDER"),
        "llm_model": get_env(os.environ, "SKILL_REVISE_REVISION_LLM_MODEL"),
    }


def _compact_summary_payload(
    summary: dict[str, Any],
    *,
    experiment_config: dict[str, Any],
    completed: bool,
    num_completed: int,
    num_expected: int,
    full_output: str | Path,
) -> dict[str, Any]:
    """Include settings and the full result path alongside compact metrics."""

    return {
        **summary,
        "completed": completed,
        "num_completed": num_completed,
        "num_expected": num_expected,
        "experiment_config": experiment_config,
        "full_run": _display_path(full_output),
    }


def _display_path(path: str | Path | None) -> str | None:
    """Keep recorded paths readable without persisting host directory prefixes."""

    if not path:
        return None
    supplied = Path(path).expanduser()
    if not supplied.is_absolute():
        return supplied.as_posix()
    try:
        return supplied.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return supplied.name


def _redacted_url(value: str | None) -> str | None:
    if not value:
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return "<redacted-invalid-url>"
    if not parsed.scheme or not parsed.netloc:
        return value

    host = parsed.hostname or ""
    try:
        port = parsed.port
    except ValueError:
        return "<redacted-invalid-url>"
    if port is not None:
        host = f"{host}:{port}"
    if parsed.username is not None or parsed.password is not None:
        host = f"<redacted>@{host}"
    sensitive_markers = ("api-key", "apikey", "api_key", "password", "secret", "token", "key")
    query = [
        (key, "<redacted>" if any(marker in key.lower() for marker in sensitive_markers) else item)
        for key, item in parse_qsl(parsed.query, keep_blank_values=True)
    ]
    return urlunsplit((parsed.scheme, host, parsed.path, urlencode(query), parsed.fragment))


def _redacted_argv(command: str | list[str] | tuple[str, ...] | None) -> list[str] | None:
    if not command:
        return None
    argv = shlex.split(command) if isinstance(command, str) else [str(item) for item in command]
    redacted: list[str] = []
    redact_next = False
    sensitive_options = {"-h", "--header"}
    for token in argv:
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        if "://" in token and not token.startswith("-"):
            redacted.append(_redacted_url(token) or token)
            continue
        if token.startswith("-"):
            option, separator, value = token.partition("=")
            if option.lower() in sensitive_options or _sensitive_name(option):
                if separator:
                    redacted.append(f"{option}=<redacted>")
                else:
                    redacted.append(_redact_local_path_token(option))
                    redact_next = True
                continue
            if "=" in token:
                redacted_value = _redacted_url(value) if "://" in value else _redact_local_path_token(value)
                redacted.append(f"{option}={redacted_value}")
                continue
            redacted.append(_redact_local_path_token(token))
            continue
        if "=" in token and not token.startswith("-"):
            name, value = token.split("=", 1)
            if _sensitive_name(name):
                redacted.append(f"{name}=<redacted>")
                continue
            redacted_value = _redacted_url(value) if "://" in value else _redact_local_path_token(value)
            redacted.append(f"{name}={redacted_value}")
            continue
        redacted.append(_redact_local_path_token(token))
    return redacted


def _uses_bundled_llm_command(command: str | list[str] | tuple[str, ...] | None) -> bool:
    if not command:
        return False
    argv = shlex.split(command) if isinstance(command, str) else [str(item) for item in command]
    return any(
        item == "skillrevise.llm.command" or Path(item).name == "skillrevise-llm"
        for item in argv
    )


def _sensitive_name(value: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    parts = set(normalized.split("_"))
    return bool(
        {"password", "passwd", "secret", "token", "authorization", "credential"} & parts
        or normalized in {"key", "apikey", "api_key"}
        or normalized.endswith("_key")
    )


def _redact_local_path_token(value: str) -> str:
    if not value.startswith(("/", "~/")):
        return value
    supplied = Path(value).expanduser()
    return supplied.name or "<absolute-path>"


def _environment_int(name: str, default: int) -> int:
    raw = get_env(os.environ, name)
    if raw in (None, ""):
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def _load_baseline_trace_cache(
    path: str | Path,
    *,
    expected_config: dict[str, Any],
    expected_tasks: list[Any],
) -> dict[str, ExecutionTrace]:
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Could not read --baseline-run {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("--baseline-run must contain a top-level JSON object.")
    _validate_baseline_run_config(payload, expected_config)
    items = payload.get("baseline_results")
    if not isinstance(items, list):
        raise SystemExit("--baseline-run must point to a baseline-only run JSON containing baseline_results.")

    expected_by_id = {task.task_id: task for task in expected_tasks}
    traces: dict[str, ExecutionTrace] = {}
    seen_task_ids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise SystemExit("--baseline-run contains a non-object baseline result.")
        task_data = item.get("task")
        trace_data = item.get("no_skill")
        if not isinstance(task_data, dict) or not isinstance(trace_data, dict):
            raise SystemExit("Each --baseline-run result must contain task and no_skill objects.")
        try:
            trace = _execution_trace_from_json(trace_data)
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit(f"Invalid no-skill trace in --baseline-run: {exc}") from exc
        task_id = str(task_data.get("task_id", ""))
        if not task_id or trace.task_id != task_id:
            raise SystemExit("--baseline-run task and trace task_id values do not match.")
        if task_id in seen_task_ids:
            raise SystemExit(f"--baseline-run contains duplicate task_id {task_id!r}.")
        seen_task_ids.add(task_id)
        if trace.skill_version is not None:
            raise SystemExit(f"--baseline-run trace for {task_id!r} is not a no-skill trace.")
        if task_id not in expected_by_id:
            continue
        expected_task = to_public_jsonable(expected_by_id[task_id])
        if task_data != expected_task:
            raise SystemExit(f"--baseline-run task contract differs for task_id {task_id!r}.")
        if trace.metadata.get("evaluation_valid") is not True:
            raise SystemExit(f"--baseline-run trace for {task_id!r} is not marked evaluation_valid=true.")
        if trace_outcome_score(trace) is None or trace.metadata.get("evaluation_forced_failed_after_retries"):
            raise SystemExit(f"--baseline-run trace for {task_id!r} is not a valid completed evaluation.")
        if trace.status == "timeout" or trace.metadata.get("timed_out"):
            raise SystemExit(f"--baseline-run trace for {task_id!r} timed out.")
        if not trace.events and trace.tool_calls == 0:
            raise SystemExit(f"--baseline-run trace for {task_id!r} has no execution evidence.")
        if trace.metadata.get("repeat_index") != 0:
            raise SystemExit(f"--baseline-run trace for {task_id!r} is not scoped to repeat 0.")
        retry_attempts = trace.metadata.get("evaluation_retry_attempts")
        if not isinstance(retry_attempts, int) or isinstance(retry_attempts, bool):
            raise SystemExit(f"--baseline-run trace for {task_id!r} lacks retry accounting.")
        configured_attempts = expected_config.get("evaluation_retry_attempts")
        if not (1 <= retry_attempts <= configured_attempts):
            raise SystemExit(f"--baseline-run trace for {task_id!r} has incompatible retry accounting.")
        retry_max = trace.metadata.get("evaluation_retry_max_attempts")
        if (
            not isinstance(retry_max, int)
            or isinstance(retry_max, bool)
            or retry_max != configured_attempts
        ):
            raise SystemExit(f"--baseline-run trace for {task_id!r} has a different retry protocol.")
        final_attempt = trace.metadata.get("evaluation_attempt")
        if (
            not isinstance(final_attempt, int)
            or isinstance(final_attempt, bool)
            or final_attempt != retry_attempts
        ):
            raise SystemExit(f"--baseline-run trace for {task_id!r} has inconsistent retry accounting.")
        traces[trace.task_id] = trace
    missing = sorted(set(expected_by_id) - set(traces))
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        raise SystemExit(f"--baseline-run is missing selected tasks: {preview}{suffix}")
    return traces


def _validate_baseline_run_config(payload: dict[str, Any], expected: dict[str, Any]) -> None:
    if payload.get("completed") is not True:
        raise SystemExit("--baseline-run is incomplete and cannot be reused.")
    config = payload.get("experiment_config")
    if not isinstance(config, dict) or config.get("baseline_only") is not True:
        raise SystemExit("--baseline-run must be a completed baseline-only artifact with experiment_config.")
    source_repeat = config.get("repeat")
    if not isinstance(source_repeat, int) or isinstance(source_repeat, bool) or source_repeat != 1:
        raise SystemExit("--baseline-run reuse requires a single-repeat source artifact.")
    executor_id = expected.get("executor_id")
    if not isinstance(executor_id, str) or not executor_id.strip():
        raise SystemExit("--baseline-run requires a non-empty --executor-id.")

    # Compare evaluation settings rather than code files or dataset-wide hashes.
    # Selected task contents are checked separately when loading the traces.
    comparable_fields = (
        "manifest_kind",
        "adapter_mode",
        "mock_execution",
        "executor_id",
        "harness_argv",
        "verifier_argv",
        "disable_verifier",
        "evaluation_retry_attempts",
        "budget_seconds",
    )
    mismatches = [
        field for field in comparable_fields
        if field not in config or config[field] != expected.get(field)
    ]
    if mismatches:
        raise SystemExit(
            "--baseline-run is incompatible with the current evaluation settings: "
            + ", ".join(mismatches)
        )

    items = payload.get("baseline_results")
    completed = payload.get("num_completed")
    expected_count = payload.get("num_expected")
    valid_counts = all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in (completed, expected_count)
    )
    if not isinstance(items, list) or not valid_counts or completed != expected_count or completed != len(items):
        raise SystemExit("--baseline-run completion counts do not match its baseline results.")


def _execution_trace_from_json(data: dict[str, Any]) -> ExecutionTrace:
    run_id = _required_string(data, "run_id")
    task_id = _required_string(data, "task_id")
    skill_version = data.get("skill_version")
    if skill_version is not None and not isinstance(skill_version, str):
        raise ValueError("skill_version must be a string or null")
    success = data.get("success")
    if not isinstance(success, bool):
        raise ValueError("success must be a boolean")
    status = _required_string(data, "status").strip().lower()
    if status not in {"success", "failure", "failed", "timeout"}:
        raise ValueError(f"unsupported status {status!r}")
    if success != (status == "success"):
        raise ValueError("success and status are inconsistent")

    tokens = _nonnegative_int(data, "tokens")
    tool_calls = _nonnegative_int(data, "tool_calls")
    steps = _nonnegative_int(data, "steps")
    latency_seconds = _nonnegative_finite_number(data, "latency_seconds")
    started_at = _required_string(data, "started_at", allow_empty=True)
    ended_at = _required_string(data, "ended_at", allow_empty=True)
    outcome_summary = _required_string(data, "outcome_summary", allow_empty=True)
    events_data = data.get("events")
    metadata = data.get("metadata")
    if not isinstance(events_data, list):
        raise ValueError("events must be a list")
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    reward = metadata.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        raise ValueError("metadata.reward must be a number")
    reward_value = float(reward)
    if not math.isfinite(reward_value) or not 0.0 <= reward_value <= 1.0:
        raise ValueError("metadata.reward must be finite and in [0, 1]")
    if success and reward_value <= 0.0:
        raise ValueError("a successful trace must have positive reward")
    if not success and reward_value >= 1.0:
        raise ValueError("a failed trace cannot have reward 1")

    return ExecutionTrace(
        run_id=run_id,
        task_id=task_id,
        skill_version=skill_version,
        success=success,
        status=status,
        started_at=started_at,
        ended_at=ended_at,
        tokens=tokens,
        tool_calls=tool_calls,
        steps=steps,
        latency_seconds=latency_seconds,
        outcome_summary=outcome_summary,
        events=[_trajectory_event_from_json(event) for event in events_data],
        metadata=dict(metadata),
    )


def _trajectory_event_from_json(data: Any) -> TrajectoryEvent:
    if not isinstance(data, dict):
        raise ValueError("each event must be an object")
    step_index = _nonnegative_int(data, "step_index")
    kind = _required_string(data, "kind")
    summary = _required_string(data, "summary", allow_empty=True)
    evidence = data.get("evidence", "")
    metadata = data.get("metadata", {})
    if not isinstance(evidence, str):
        raise ValueError("event evidence must be a string")
    if not isinstance(metadata, dict):
        raise ValueError("event metadata must be an object")
    return TrajectoryEvent(
        step_index=step_index,
        kind=kind,
        summary=summary,
        evidence=evidence,
        metadata=dict(metadata),
    )


def _required_string(data: dict[str, Any], field: str, *, allow_empty: bool = False) -> str:
    value = data.get(field)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        suffix = "" if allow_empty else " and non-empty"
        raise ValueError(f"{field} must be a string{suffix}")
    return value


def _nonnegative_int(data: dict[str, Any], field: str) -> int:
    value = data.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _nonnegative_finite_number(data: dict[str, Any], field: str) -> float:
    value = data.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{field} must be finite and non-negative")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run SkillRevise skill generation, diagnosis, and revision.")
    parser.add_argument("tasks", help="Path to a JSON file containing task specs.")
    parser.add_argument("--output", default="skillrevise_run.json", help="Where to save the run artifact.")
    parser.add_argument("--summary-output", help="Optional path for a compact summary JSON artifact.")
    parser.add_argument("--task-id", action="append", help="Run only the given task id. Can be repeated.")
    parser.add_argument("--family", action="append", help="Run only tasks from the given family. Can be repeated.")
    parser.add_argument("--limit", type=int, help="Run at most this many tasks after filtering.")
    parser.add_argument(
        "--max-revisions",
        type=int,
        default=3,
        help="Maximum attempted repair/re-evaluation rounds (paper default: 3).",
    )
    parser.add_argument(
        "--continue-after-non-improving-revision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use each evaluated candidate as the next search state even when it does not beat the "
            "incumbent (paper default); final selection still returns the best observed utility."
        ),
    )
    parser.add_argument(
        "--stop-on-success",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop generating candidates after the first verifier success (reported-run default).",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Repeat each selected task this many times.")
    parser.add_argument(
        "--experiment-mode",
        choices=("skillrevise", "unstructured-repeated-revision"),
        default="skillrevise",
        help=(
            "Run the full SkillRevise lifecycle or the camera-ready matched-budget control that "
            "uses direct verifier-visible feedback and returns terminal v_k."
        ),
    )
    parser.add_argument(
        "--executor-id",
        help=(
            "Optional label for the concrete executor/model/harness configuration. "
            "Required when reusing --baseline-run to avoid mixing executors."
        ),
    )
    parser.add_argument("--budget-seconds", type=int, help="Override each task timeout/budget in seconds.")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Run only the no-skill baseline for each selected task and skip skill generation/revision.",
    )
    parser.add_argument(
        "--baseline-run",
        help="Reuse no-skill traces from a previous baseline-only run JSON instead of rerunning them.",
    )
    parser.add_argument(
        "--utility-preset",
        choices=tuple(sorted(UTILITY_PRESETS)),
        default="full",
        help="Utility weighting preset for selection and reporting.",
    )
    parser.add_argument("--utility-alpha", type=float, help="Override same-task reward/success gain weight.")
    parser.add_argument("--utility-beta", type=float, help="Override efficiency gain weight.")
    parser.add_argument("--utility-gamma", type=float, help="Override transfer gain weight.")
    parser.add_argument("--utility-lambda", type=float, help="Override interference penalty weight.")
    parser.add_argument(
        "--manifest-kind",
        choices=("generic", "skillsbench", "skilllearnbench", "alfworld"),
        default="generic",
        help="How to interpret the task manifest.",
    )
    parser.add_argument("--workspace-root", help="Workspace root used to resolve relative repo paths.")
    parser.add_argument(
        "--harness-command",
        help=(
            "External harness command for benchmark execution. The command must write the JSON trace named by "
            "SKILL_REVISE_TRACE_PATH; success also requires an independent verifier or a validated "
            "self-verification receipt."
        ),
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Explicitly use the deterministic development adapter; never use this for paper results.",
    )
    parser.add_argument("--verifier-command", help="Optional verifier command override.")
    parser.add_argument(
        "--disable-verifier",
        action="store_true",
        help=(
            "Skip the separate verifier only when the harness emits a validated "
            "skillrevise.self-verification.v1 receipt; otherwise the evaluation fails closed."
        ),
    )
    parser.add_argument("--artifacts-root", help="Optional artifact directory for real benchmark runs.")
    parser.add_argument(
        "--max-heldout",
        type=int,
        default=0,
        help=(
            "Maximum sibling tasks used for optional cross-task transfer selection. "
            "The camera-ready main protocol uses 0 and reports transfer separately."
        ),
    )
    parser.add_argument(
        "--author-mode",
        choices=(
            "template",
            "prior",
            "llm",
            "llm-principle",
            "llm-principle-bank",
            "llm-naive",
            "llm-skill-creator",
        ),
        default="template",
        help="How to generate the initial skill.",
    )
    parser.add_argument(
        "--ablation-condition",
        choices=("full", "no-principle-memory", "no-diagnosis", "no-principle-memory-no-diagnosis"),
        default="full",
        help=(
            "Convenience 2x2 ablation switch. full keeps principle memory and diagnosis; "
            "no-principle-memory disables principle-bank retrieval/absorption in authoring and revision; "
            "no-diagnosis withholds diagnosis while still allowing revision; the combined condition disables both."
        ),
    )
    parser.add_argument(
        "--diagnosis-mode",
        choices=("heuristic", "llm", "none"),
        default="heuristic",
        help=(
            "How to diagnose skill failures. heuristic deterministically constructs execution-grounded "
            "Diagnosis without an LLM call and matches the reported SkillsBench cost profile; llm is an "
            "optional configuration that adds a separate logical call per diagnosed round."
        ),
    )
    parser.add_argument(
        "--authoring-principle-interface",
        choices=("legacy", "action-map"),
        default=get_env(os.environ, "SKILL_REVISE_AUTHORING_PRINCIPLE_INTERFACE", "legacy"),
        help=(
            "How v0 direct skill authoring turns retrieved principles into the initial skill. "
            "Use legacy to restore the previous prompt behavior."
        ),
    )
    parser.add_argument(
        "--revision-mode",
        choices=("heuristic", "llm", "llm-structured", "llm-principle-bank", "llm-freeform"),
        default="heuristic",
        help="How to revise skills.",
    )
    parser.add_argument(
        "--revision-ablation",
        choices=tuple(sorted(REVISION_ABLATIONS)),
        default="none",
        help=(
            "Structured-revision ablation switch. no-execution-anchors removes execution-anchor "
            "requirements and trace fields; no-preserve-ledger removes preserve ledger/risk fields."
        ),
    )
    parser.add_argument("--principle-bank", help="Optional JSON repair-principle bank for structured LLM revision.")
    parser.add_argument(
        "--principle-limit",
        type=int,
        help="Maximum number of retrieved repair principles injected into structured LLM revision.",
    )
    parser.add_argument(
        "--principle-retrieval",
        choices=("legacy", "bm25", "dense", "hybrid-rrf"),
        default="hybrid-rrf",
        help=(
            "Principle-bank retrieval backend. hybrid-rrf follows the SkillsBench-style "
            "BM25 + dense embedding + reciprocal-rank-fusion setup."
        ),
    )
    parser.add_argument(
        "--principle-embedding-model",
        default=get_env(
            os.environ,
            "SKILL_REVISE_PRINCIPLE_EMBEDDING_MODEL",
            "qwen/qwen3-embedding-4b",
        ),
        help="Embedding model name used by dense/hybrid principle retrieval.",
    )
    parser.add_argument(
        "--principle-embedding-url",
        help=(
            "OpenAI-compatible embeddings endpoint or base URL. If omitted, dense retrieval "
            "uses SKILL_REVISE_PRINCIPLE_EMBEDDING_URL from the environment or local config."
        ),
    )
    parser.add_argument(
        "--principle-embedding-cache",
        help="Optional JSON cache file for principle/query embeddings.",
    )
    parser.add_argument("--principle-keyword-weight", type=float, default=0.5, help="RRF weight for BM25 retrieval.")
    parser.add_argument(
        "--principle-semantic-weight",
        type=float,
        default=0.5,
        help="RRF weight for dense embedding retrieval.",
    )
    parser.add_argument("--principle-rrf-k", type=int, default=60, help="RRF fusion constant.")
    parser.add_argument(
        "--principle-dense-content-weight",
        type=float,
        default=0.05,
        help="Dense retrieval weight for full principle content versus metadata.",
    )
    parser.add_argument(
        "--enable-principle-absorption",
        action="store_true",
        help=(
            "Enable explicit post-episode/calibration absorption. Leave this off during evaluation so the bank "
            "remains read-only."
        ),
    )
    parser.add_argument(
        "--principle-absorption-mode",
        choices=tuple(sorted(ABSORPTION_MODES)),
        default=LLM_ABSORPTION_MODE,
        help=(
            "How validated episodes are abstracted. The camera-ready protocol uses llm; "
            "legacy-heuristic-demo is retained only for development compatibility."
        ),
    )
    parser.add_argument(
        "--disable-principle-memory",
        action="store_true",
        help=(
            "Ablation switch: do not inject retrieved principle-bank entries into v0 authoring or revision, "
            "and do not absorb new principles."
        ),
    )
    parser.add_argument(
        "--principle-bank-output",
        help="Optional path to write the updated principle bank after absorption.",
    )
    parser.add_argument("--llm-command", help="External LLM command that reads prompt from stdin and writes response to stdout.")
    parser.add_argument(
        "--llm-timeout",
        type=int,
        help=(
            "Outer timeout for each LLM command call. Defaults to 600 seconds for custom commands; "
            "for the bundled provider wrapper it is derived from the configured HTTP retry budget."
        ),
    )
    parser.add_argument("--initial-skill", help="Optional Markdown skill file to use as the initial skill.")
    parser.add_argument(
        "--initial-skill-version",
        default="v0",
        help="Version label to assign to --initial-skill before revision numbering continues.",
    )
    parser.add_argument(
        "--strict-llm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Fail on LLM authoring, optional LLM Diagnosis, revision, or absorption errors instead of "
            "silently falling back or skipping a malformed abstraction."
        ),
    )
    args = parser.parse_args(argv)
    _apply_ablation_condition(args)
    _validate_numeric_arguments(parser, args)
    try:
        args.llm_timeout = _resolve_llm_timeout(args)
    except ValueError as exc:
        parser.error(str(exc))

    if args.experiment_mode == "unstructured-repeated-revision":
        if args.enable_principle_absorption:
            parser.error("The unstructured repeated-revision control cannot absorb principles.")
        if args.ablation_condition != "full" or args.revision_ablation != "none":
            parser.error("Do not combine the unstructured control with within-framework ablation flags.")
        if not args.initial_skill:
            parser.error(
                "The unstructured repeated-revision control requires --initial-skill so it starts from the "
                "same task-specific S0 as the matched SkillRevise run."
            )
        if args.initial_skill_version != "v0":
            parser.error(
                "The camera-ready unstructured repeated-revision control requires "
                "--initial-skill-version v0."
            )
        args.disable_principle_memory = True
        args.diagnosis_mode = "none"
        args.revision_mode = "llm-unstructured"
        args.stop_on_success = False

    if args.max_revisions < 0:
        parser.error("--max-revisions must be >= 0")
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    if not args.continue_after_non_improving_revision:
        parser.error(
            "--no-continue-after-non-improving-revision is incompatible with the camera-ready lifecycle."
        )
    if args.mock and args.harness_command:
        parser.error("Choose exactly one execution adapter: --mock or --harness-command.")
    if args.baseline_only and args.baseline_run:
        parser.error("--baseline-only cannot be combined with --baseline-run.")
    if args.baseline_run and args.repeat != 1:
        parser.error("--baseline-run cannot be reused with --repeat greater than 1.")
    if args.baseline_run and not (args.executor_id or "").strip():
        parser.error("--baseline-run requires a non-empty --executor-id.")
    if args.enable_principle_absorption and args.disable_principle_memory:
        parser.error("--enable-principle-absorption cannot be combined with --disable-principle-memory.")
    if _uses_paper_component_ablation(args) and not args.initial_skill:
        parser.error(
            "Paper-matched component ablations require --initial-skill so every condition shares the same S0."
        )
    if not args.mock and not args.harness_command:
        parser.error(
            "No execution adapter configured. Pass --harness-command for benchmark runs, "
            "or explicitly pass --mock for a synthetic development smoke check."
        )

    if args.manifest_kind == "skillsbench":
        tasks = SkillsBenchTaskLoader(args.workspace_root).load(args.tasks)
    elif args.manifest_kind == "skilllearnbench":
        tasks = SkillLearnBenchTaskLoader(args.workspace_root).load(args.tasks)
    elif args.manifest_kind == "alfworld":
        tasks = ALFWorldTaskLoader(args.workspace_root).load(args.tasks)
    else:
        tasks = load_tasks(args.tasks)
    tasks = require_unique_task_ids(tasks, source=str(args.tasks))
    tasks = _filter_tasks(tasks, task_ids=args.task_id, families=args.family, limit=args.limit)
    tasks = _apply_budget_override(tasks, args.budget_seconds)
    if (args.experiment_mode == "unstructured-repeated-revision" or _uses_paper_component_ablation(args)) and len(tasks) != 1:
        parser.error(
            "Paper-matched controls use one task-specific --initial-skill file at a time; "
            "select exactly one task with --task-id or --limit 1."
        )
    families = build_family_index(tasks)
    weights = _resolve_utility_weights(args)
    experiment_config = _experiment_config(args, weights, tasks=tasks)

    if args.harness_command:
        artifact_store = ArtifactStore(args.artifacts_root) if args.artifacts_root else None
        verifier = CommandVerifier(args.verifier_command) if args.verifier_command else None
        adapter = SkillsBenchAgentAdapter(
            harness=CommandAgentHarness(args.harness_command),
            artifact_store=artifact_store,
            verifier=verifier,
            disable_verifier=args.disable_verifier,
        )
    elif args.mock:
        adapter = MockAgentAdapter()
    else:  # guarded above; keeps type checkers and future refactors fail closed
        raise AssertionError("execution adapter validation did not run")

    if args.baseline_only:
        baseline_runner = PairedRunner(adapter, weights=weights)
        baseline_items = []
        for repeat_index in range(args.repeat):
            baseline_runner.start_repeat(repeat_index)
            for task in tasks:
                trace = baseline_runner.evaluate_baseline(task)
                baseline_items.append((task, trace))
                summary = summarize_baseline_runs(baseline_items)
                write_public_json(
                    args.output,
                    {
                        "experiment_config": experiment_config,
                        "completed": False,
                        "num_completed": len(baseline_items),
                        "num_expected": len(tasks) * args.repeat,
                        "summary": summary,
                        "baseline_results": [
                            {"task": to_jsonable(item_task), "no_skill": to_jsonable(item_trace)}
                            for item_task, item_trace in baseline_items
                        ],
                    },
                )
                if args.summary_output:
                    write_public_json(
                        args.summary_output,
                        _compact_summary_payload(
                            summary,
                            experiment_config=experiment_config,
                            completed=False,
                            num_completed=len(baseline_items),
                            num_expected=len(tasks) * args.repeat,
                            full_output=args.output,
                        ),
                    )
                score = trace.metadata.get("reward")
                print(
                    f"{task.task_id}: repeat={repeat_index} "
                    f"no-skill success={trace.success} reward={score} status={trace.status}"
                )

        summary = summarize_baseline_runs(baseline_items)
        write_public_json(
            args.output,
            {
                "experiment_config": experiment_config,
                "completed": True,
                "num_completed": len(baseline_items),
                "num_expected": len(tasks) * args.repeat,
                "summary": summary,
                "baseline_results": [
                    {"task": to_jsonable(task), "no_skill": to_jsonable(trace)} for task, trace in baseline_items
                ],
            },
        )
        if args.summary_output:
            write_public_json(
                args.summary_output,
                _compact_summary_payload(
                    summary,
                    experiment_config=experiment_config,
                    completed=True,
                    num_completed=len(baseline_items),
                    num_expected=len(tasks) * args.repeat,
                    full_output=args.output,
                ),
            )
        print(f"Wrote {len(baseline_items)} baseline task reports to {args.output}")
        if args.summary_output:
            print(f"Wrote compact baseline summary to {args.summary_output}")
        return

    llm = CommandLLMClient(args.llm_command, timeout_seconds=args.llm_timeout) if args.llm_command else None
    if (
        args.author_mode
        in {"llm", "llm-principle", "llm-principle-bank", "llm-naive", "llm-skill-creator"}
        or args.diagnosis_mode == "llm"
        or args.revision_mode
        in {"llm", "llm-structured", "llm-principle-bank", "llm-freeform", "llm-unstructured"}
        or (args.enable_principle_absorption and args.principle_absorption_mode == LLM_ABSORPTION_MODE)
    ) and llm is None:
        parser.error("--llm-command is required when any mode is set to llm")

    principle_path = args.principle_bank
    principle_limit = args.principle_limit if args.principle_limit is not None else 4
    principle_retrieval_config = PrincipleRetrievalConfig(
        method=args.principle_retrieval,
        embedding_model=args.principle_embedding_model,
        embedding_url=args.principle_embedding_url,
        embedding_cache=args.principle_embedding_cache,
        keyword_weight=args.principle_keyword_weight,
        semantic_weight=args.principle_semantic_weight,
        rrf_k=args.principle_rrf_k,
        dense_content_weight=args.principle_dense_content_weight,
    )
    principle_bank = (
        PrincipleBank.from_json(principle_path, retrieval_config=principle_retrieval_config)
        if principle_path
        else PrincipleBank.with_seed_principles(retrieval_config=principle_retrieval_config)
    )

    if args.initial_skill:
        author = FileSkillAuthor(args.initial_skill, version=args.initial_skill_version)
    elif args.author_mode in {"llm", "llm-principle", "llm-principle-bank"}:
        authoring_principle_bank = (
            principle_bank
            if args.author_mode == "llm-principle-bank" and not args.disable_principle_memory
            else None
        )
        author = LLMSkillAuthor(
            llm,
            prompt_builder=SkillAuthoringPromptBuilder(
                principle_bank=authoring_principle_bank,
                principle_limit=principle_limit,
                principle_interface=args.authoring_principle_interface,
            ),
            allow_fallback=not args.strict_llm,
        )  # type: ignore[arg-type]
    elif args.author_mode == "llm-naive":
        author = LLMSkillAuthor(
            llm,
            prompt_builder=NaiveSkillAuthoringPromptBuilder(),
            fallback_author=TemplateSkillAuthor(),
            allow_fallback=not args.strict_llm,
        )  # type: ignore[arg-type]
    elif args.author_mode == "llm-skill-creator":
        author = LLMSkillAuthor(
            llm,
            prompt_builder=SkillCreatorPromptBuilder(),
            fallback_author=TemplateSkillAuthor(),
            allow_fallback=not args.strict_llm,
        )  # type: ignore[arg-type]
    elif args.author_mode == "prior":
        author = PriorGuidedSkillAuthor()
    else:
        author = TemplateSkillAuthor()

    if args.diagnosis_mode == "llm":
        diagnoser = LLMDiagnoser(llm, allow_fallback=not args.strict_llm)  # type: ignore[arg-type]
    elif args.diagnosis_mode == "none":
        diagnoser = NoOpDiagnoser()
    else:
        diagnoser = HeuristicDiagnoser()
    if args.revision_mode == "llm-unstructured":
        reviser = UnstructuredLLMRevisionEngine(
            llm,
            allow_fallback=not args.strict_llm,
        )  # type: ignore[arg-type]
    elif args.revision_mode == "llm-freeform":
        reviser = FreeFormLLMRevisionEngine(
            llm,
            allow_fallback=not args.strict_llm,
        )  # type: ignore[arg-type]
    elif args.revision_mode in {"llm", "llm-structured", "llm-principle-bank"}:
        reviser = LLMRevisionEngine(
            llm,
            principle_bank=principle_bank,
            principle_limit=principle_limit,
            allow_fallback=not args.strict_llm,
            use_principle_memory=not args.disable_principle_memory,
            revision_ablation=args.revision_ablation,
        )  # type: ignore[arg-type]
    else:
        reviser = HeuristicRevisionEngine()
    principle_absorber = (
        PrincipleAbsorber(
            principle_bank,
            llm=llm if args.principle_absorption_mode == LLM_ABSORPTION_MODE else None,
            abstraction_mode=args.principle_absorption_mode,
            allow_abstraction_failure=not args.strict_llm,
        )
        if args.enable_principle_absorption and not args.disable_principle_memory
        else None
    )

    baseline_traces = (
        _load_baseline_trace_cache(
            args.baseline_run,
            expected_config=experiment_config,
            expected_tasks=tasks,
        )
        if args.baseline_run
        else None
    )
    runner = PairedRunner(
        adapter,
        weights=weights,
        baseline_traces=baseline_traces,
    )
    if args.experiment_mode == "unstructured-repeated-revision":
        loop = UnstructuredRepeatedRevisionLoop(
            author=author,
            runner=runner,
            reviser=reviser,
            max_revisions=args.max_revisions,
        )
    else:
        loop = HarnessLoop(
            author=author,
            runner=runner,
            diagnoser=diagnoser,
            reviser=reviser,
            max_revisions=args.max_revisions,
            principle_absorber=principle_absorber,
            continue_after_non_improving_revision=args.continue_after_non_improving_revision,
            stop_on_success=args.stop_on_success,
            require_diagnosis_for_revision=args.diagnosis_mode != "none",
        )

    results = []
    for repeat_index in range(args.repeat):
        runner.start_repeat(repeat_index)
        for task in tasks:
            heldout = (
                []
                if args.experiment_mode == "unstructured-repeated-revision"
                else select_sibling_tasks(task, families, max_tasks=args.max_heldout)
            )
            result = loop.run_task(task, heldout_tasks=heldout)
            results.append(result)
            if args.principle_bank_output and not args.disable_principle_memory:
                principle_bank.write_json(args.principle_bank_output)
            summary = summarize_results(results)
            write_public_json(
                args.output,
                {
                    "experiment_config": experiment_config,
                    "completed": False,
                    "num_completed": len(results),
                    "num_expected": len(tasks) * args.repeat,
                    "summary": summary,
                    "absorbed_principles": to_jsonable(loop.absorbed_principles),
                    "results": [to_jsonable(item) for item in results],
                },
            )
            if args.summary_output:
                write_public_json(
                    args.summary_output,
                    _compact_summary_payload(
                        summary,
                        experiment_config=experiment_config,
                        completed=False,
                        num_completed=len(results),
                        num_expected=len(tasks) * args.repeat,
                        full_output=args.output,
                    ),
                )
            print(
                f"{task.task_id}: repeat={repeat_index} selected {result.selected_skill.version} "
                f"score={result.selected_evaluation.utility.overall_score:.3f} "
                f"success={result.selected_evaluation.with_skill.success}"
            )

    if args.principle_bank_output and not args.disable_principle_memory:
        principle_bank.write_json(args.principle_bank_output)
    summary = summarize_results(results)
    write_public_json(
        args.output,
        {
            "experiment_config": experiment_config,
            "completed": True,
            "num_completed": len(results),
            "num_expected": len(tasks) * args.repeat,
            "summary": summary,
            "absorbed_principles": to_jsonable(loop.absorbed_principles),
            "results": [to_jsonable(result) for result in results],
        },
    )
    if args.summary_output:
        write_public_json(
            args.summary_output,
            _compact_summary_payload(
                summary,
                experiment_config=experiment_config,
                completed=True,
                num_completed=len(results),
                num_expected=len(tasks) * args.repeat,
                full_output=args.output,
            ),
        )
    print(f"Wrote {len(results)} task reports to {args.output}")
    if args.summary_output:
        print(f"Wrote compact summary to {args.summary_output}")
    if args.principle_bank_output and not args.disable_principle_memory:
        print(f"Wrote principle bank to {args.principle_bank_output}")


if __name__ == "__main__":
    main()
