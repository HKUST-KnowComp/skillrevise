from __future__ import annotations

from pathlib import Path

import pytest

from skillrevise.core.artifacts import ArtifactStore


@pytest.mark.parametrize(
    "task_id",
    [
        "",
        "/absolute",
        "../escape",
        "family/../../escape",
        "family//task",
        r"..\escape",
    ],
)
def test_artifact_store_rejects_unsafe_task_id(tmp_path: Path, task_id: str) -> None:
    store = ArtifactStore(tmp_path / "artifacts")

    with pytest.raises(ValueError):
        store.start_run(task_id, "v0")

    assert not (tmp_path / "escape").exists()


def test_artifact_store_allows_safe_hierarchical_task_id(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")

    run_dir = store.start_run("family/task-1", "v0")

    run_dir.relative_to(store.root)
    assert run_dir.parent == store.root / "family" / "task-1"


def test_artifact_store_uses_unique_run_directories_for_fast_repeats(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")

    first = store.start_run("safe-task", "v0")
    second = store.start_run("safe-task", "v0")

    assert first != second


@pytest.mark.parametrize("label", ["", ".", "..", "../v0", "family/v0", r"family\v0"])
def test_artifact_store_rejects_unsafe_run_label(tmp_path: Path, label: str) -> None:
    store = ArtifactStore(tmp_path / "artifacts")

    with pytest.raises(ValueError):
        store.start_run("safe-task", label)


def test_artifact_store_rejects_escape_filename_and_external_run_dir(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    run_dir = store.start_run("safe-task", "v0")
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ValueError):
        store.write_text("../../escape.txt", "unsafe", run_dir)
    with pytest.raises(ValueError):
        store.write_text("artifact.txt", "unsafe", outside)

    assert not (store.root / "escape.txt").exists()
