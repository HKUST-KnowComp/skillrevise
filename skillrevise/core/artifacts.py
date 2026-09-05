from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skillrevise.core.io import to_public_jsonable
from skillrevise.core.models import ExecutionTrace, Skill, TaskSpec


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def start_run(self, task_id: str, label: str) -> Path:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        task_dir = self._task_dir(task_id)
        safe_label = self._path_component(label, field="label")
        run_dir = self._within_root(task_dir / f"{timestamp}-{safe_label}")
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def write_task(self, task: TaskSpec, run_dir: str | Path) -> Path:
        return self.write_json("task.json", to_public_jsonable(task), run_dir)

    def write_skill(self, skill: Skill, run_dir: str | Path, filename: str | None = None) -> Path:
        target = self._artifact_path(run_dir, filename or f"skill_{skill.version}.md")
        target.write_text(skill.as_markdown())
        return target

    def write_trace(self, trace: ExecutionTrace, run_dir: str | Path, filename: str = "execution_trace.json") -> Path:
        return self.write_json(filename, to_public_jsonable(trace), run_dir)

    def write_json(self, filename: str, payload: Any, run_dir: str | Path) -> Path:
        target = self._artifact_path(run_dir, filename)
        target.write_text(
            __import__("json").dumps(payload, indent=2, ensure_ascii=True, allow_nan=False)
        )
        return target

    def write_text(self, filename: str, content: str, run_dir: str | Path) -> Path:
        target = self._artifact_path(run_dir, filename)
        target.write_text(content)
        return target

    def _task_dir(self, task_id: str) -> Path:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty string")
        if "\\" in task_id:
            raise ValueError("task_id must use forward slashes for hierarchy")
        parts = task_id.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError(f"Unsafe task_id path: {task_id!r}")
        return self._within_root(self.root.joinpath(*parts))

    def _artifact_path(self, run_dir: str | Path, filename: str) -> Path:
        run_path = self._within_root(Path(run_dir))
        if not isinstance(filename, str) or not filename:
            raise ValueError("artifact filename must be a non-empty string")
        target = (run_path / filename).resolve()
        try:
            target.relative_to(run_path)
        except ValueError as exc:
            raise ValueError(f"Artifact path escapes run directory: {filename!r}") from exc
        return self._within_root(target)

    def _within_root(self, path: str | Path) -> Path:
        candidate = Path(path).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Artifact path escapes store root: {candidate}") from exc
        return candidate

    @staticmethod
    def _path_component(value: str, *, field: str) -> str:
        if not isinstance(value, str) or not value or value in {".", ".."}:
            raise ValueError(f"{field} must be a non-empty path component")
        if "/" in value or "\\" in value:
            raise ValueError(f"Unsafe {field} path component: {value!r}")
        return value
