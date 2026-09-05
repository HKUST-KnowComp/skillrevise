from __future__ import annotations

import json
import os
from dataclasses import asdict, fields, is_dataclass
from enum import Enum
from pathlib import Path
from collections.abc import Sequence
from typing import Any

from skillrevise.core.models import TaskSpec


def load_tasks(path: str | Path) -> list[TaskSpec]:
    data = json.loads(Path(path).read_text())
    items = data["tasks"] if isinstance(data, dict) and "tasks" in data else data
    tasks: list[TaskSpec] = []
    for item in items:
        tasks.append(
            TaskSpec(
                task_id=item["task_id"],
                family=item["family"],
                instruction=item["instruction"],
                acceptance_criteria=item.get("acceptance_criteria", []),
                context=item.get("context", {}),
                tags=item.get("tags", []),
                metadata=item.get("metadata", {}),
            )
        )
    return require_unique_task_ids(tasks, source=str(path))


def require_unique_task_ids(
    tasks: Sequence[TaskSpec], *, source: str = "task collection"
) -> list[TaskSpec]:
    """Reject duplicate identifiers before baseline caching or task pairing.

    A task id is the cache and receipt key throughout the harness.  Silently
    accepting the same id for two different contracts would therefore reuse
    execution evidence across tasks.
    """

    seen: set[str] = set()
    duplicates: set[str] = set()
    normalized = list(tasks)
    for task in normalized:
        task_id = task.task_id.strip()
        if not task_id:
            raise ValueError(f"{source} contains an empty task_id.")
        if task_id in seen:
            duplicates.add(task_id)
        seen.add(task_id)
    if duplicates:
        rendered = ", ".join(repr(value) for value in sorted(duplicates))
        raise ValueError(f"{source} contains duplicate task_id values: {rendered}.")
    return normalized


def write_json(path: str | Path, payload: Any) -> None:
    output_path = Path(path)
    _write_text_atomic(
        output_path,
        json.dumps(to_jsonable(payload), indent=2, ensure_ascii=True, allow_nan=False),
    )


def write_public_json(path: str | Path, payload: Any) -> None:
    """Write a host-path-sanitized run receipt.

    Runtime task objects retain resolved paths because adapters need them.  Public
    receipts instead redact path-valued fields that point into a user's host
    filesystem.  This is not a general PII or secret scrubber: task instructions
    and execution evidence are left untouched for auditability.
    """

    output_path = Path(path)
    _write_text_atomic(
        output_path,
        json.dumps(to_public_jsonable(payload), indent=2, ensure_ascii=True, allow_nan=False),
    )


def _write_text_atomic(output_path: Path, content: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(content)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    return value


_PATH_FIELD_NAMES = {
    "alfworld_data",
    "artifact_path",
    "artifacts_root",
    "instruction_path",
    "problem_path",
    "repo_path",
    "result_path",
    "skillsbench_task_dir",
    "source_path",
    "stderr_path",
    "stdout_path",
    "task_toml_path",
    "workspace",
    "workspace_path",
    "workspace_root",
}


def to_public_jsonable(value: Any, *, _field_name: str | None = None) -> Any:
    """Convert values to JSON while removing private host path prefixes."""

    if is_dataclass(value):
        return {
            field.name: to_public_jsonable(getattr(value, field.name), _field_name=field.name)
            for field in fields(value)
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {
            str(key): to_public_jsonable(item, _field_name=str(key))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [to_public_jsonable(item, _field_name=_field_name) for item in value]
    if isinstance(value, tuple):
        return [to_public_jsonable(item, _field_name=_field_name) for item in value]
    if isinstance(value, str) and _is_path_field(_field_name):
        return _public_path_label(value, field_name=_field_name)
    return value


def _is_path_field(field_name: str | None) -> bool:
    if not field_name:
        return False
    normalized = field_name.lower()
    return normalized in _PATH_FIELD_NAMES or normalized.endswith(
        ("_path", "_root", "_directory", "_dir", "_file")
    )


def _public_path_label(value: str, *, field_name: str | None) -> str:
    if field_name == "verifier_reward_path" and value == "/logs/verifier/reward.txt":
        return value
    supplied = Path(value).expanduser()
    if not supplied.is_absolute():
        return value
    try:
        return supplied.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except (OSError, ValueError):
        return supplied.name
