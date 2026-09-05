from __future__ import annotations


# ALFWorld loader

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from skillrevise.benchmarks.alfworld import ALFWorldTaskLoader


def write_problem(root: Path, split: str, scenario: str, trial: str, instruction: str) -> Path:
    problem = root / "json_2.1.1" / split / scenario / trial
    problem.mkdir(parents=True)
    (problem / "traj_data.json").write_text(
        json.dumps({"turk_annotations": {"anns": [{"task_desc": instruction}]}})
    )
    (problem / "initial_state.pddl").write_text("(problem)")
    (problem / "game.tw-pddl").write_text("(game)")
    return problem


def test_alfworld_loader_loads_split(tmp_path: Path) -> None:
    (tmp_path / "logic").mkdir()
    (tmp_path / "logic" / "alfred.pddl").write_text("(domain)")
    problem = write_problem(
        tmp_path,
        "train",
        "pick_and_place_simple-Apple-None-Table-1",
        "trial_001",
        "put an apple on the table",
    )

    [task] = ALFWorldTaskLoader(tmp_path).load("train")

    assert task.task_id == "train__pick_and_place_simple-Apple-None-Table-1__trial_001"
    assert task.family == "pick_and_place_simple"
    assert task.instruction == "put an apple on the table"
    assert task.metadata["benchmark"] == "alfworld"
    assert task.metadata["problem_path"] == str(problem.resolve())
    assert task.context["split"] == "train"


def test_alfworld_loader_accepts_manifest_records(tmp_path: Path) -> None:
    (tmp_path / "logic").mkdir()
    (tmp_path / "logic" / "alfred.pddl").write_text("(domain)")
    problem = write_problem(
        tmp_path,
        "valid_seen",
        "look_at_obj_in_light-Book-None-DeskLamp-2",
        "trial_002",
        "look at a book under a lamp",
    )
    manifest = tmp_path / "tasks.json"
    manifest.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "custom-task",
                        "problem_path": str(problem),
                        "family": "custom-family",
                        "instruction": "Override instruction.",
                    }
                ]
            }
        )
    )

    [task] = ALFWorldTaskLoader(tmp_path).load(manifest)

    assert task.task_id == "custom-task"
    assert task.family == "custom-family"
    assert task.instruction == "Override instruction."
    assert task.metadata["split"] == "valid_seen"


# SkillsBench loader and splits

from skillrevise.benchmarks.skillsbench import SkillsBenchTaskLoader, build_family_index, family_coverage, select_sibling_tasks


def test_skillsbench_loader_normalizes_common_fields(tmp_path: Path) -> None:
    repo_root = tmp_path / "repos"
    repo_root.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "id": "task-a",
                    "subdomain": "python-ci",
                    "requirement": "Fix the CI failure.",
                    "acceptance": "Verifier passes.",
                    "repo_path": "repos/demo-repo",
                    "commit": "abc123",
                    "disable_sibling_transfer": True,
                }
            ]
        )
    )

    tasks = SkillsBenchTaskLoader(tmp_path).load(manifest)
    assert len(tasks) == 1
    task = tasks[0]
    assert task.task_id == "task-a"
    assert task.family == "python-ci"
    assert task.instruction == "Fix the CI failure."
    assert task.acceptance_criteria == ["Verifier passes."]
    assert task.metadata["repo_path"] == str((tmp_path / "repos" / "demo-repo").resolve())
    assert task.metadata["commit"] == "abc123"
    assert task.metadata["disable_sibling_transfer"] is True


def test_skillsbench_loader_rejects_duplicate_task_ids(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {"task_id": "same", "family": "one", "instruction": "A"},
                {"task_id": "same", "family": "two", "instruction": "B"},
            ]
        )
    )

    with pytest.raises(ValueError, match="duplicate task_id"):
        SkillsBenchTaskLoader().load(manifest)


def test_family_index_and_sibling_selection_are_stable(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {"task_id": "a", "family": "f1", "instruction": "A", "acceptance_criteria": []},
                {"task_id": "b", "family": "f1", "instruction": "B", "acceptance_criteria": []},
                {"task_id": "c", "family": "f2", "instruction": "C", "acceptance_criteria": []},
            ]
        )
    )
    tasks = SkillsBenchTaskLoader().load(manifest)
    families = build_family_index(tasks)
    coverage = family_coverage(tasks)

    assert coverage == {"f1": 2, "f2": 1}
    siblings = select_sibling_tasks(tasks[0], families)
    assert [item.task_id for item in siblings] == ["b"]


def test_sibling_selection_respects_standalone_task_protocol() -> None:
    standalone = TaskSpec(
        task_id="a",
        family="f1",
        instruction="A",
        acceptance_criteria=[],
        metadata={"disable_sibling_transfer": True},
    )
    sibling = TaskSpec(task_id="b", family="f1", instruction="B", acceptance_criteria=[])

    assert select_sibling_tasks(standalone, {"f1": [standalone, sibling]}) == []


# SkillsBench conversion

import json
from pathlib import Path

import pytest

from skillrevise.benchmarks.convert_skillsbench import load_skillsbench_task_directories, normalize_tasks


def test_normalize_tasks_applies_defaults_and_resolves_repo_path(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manifest = tmp_path / "skillsbench.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "id": "sb-1",
                    "subdomain": "python-ci",
                    "prompt": "Fix the failing tests.",
                    "acceptance": "pytest passes",
                    "repo_path": "repos/project-a",
                }
            ]
        )
    )

    tasks = normalize_tasks(
        manifest,
        workspace_root=workspace,
        default_verifier_command="pytest -q",
        default_timeout_seconds=1200,
        strict=True,
    )

    assert len(tasks) == 1
    assert tasks[0].task_id == "sb-1"
    assert tasks[0].family == "python-ci"
    assert tasks[0].instruction == "Fix the failing tests."
    assert tasks[0].acceptance_criteria == ["pytest passes"]
    assert tasks[0].metadata["repo_path"] == str((workspace / "repos" / "project-a").resolve())
    assert tasks[0].metadata["verifier_command"] == "pytest -q"
    assert tasks[0].metadata["timeout_seconds"] == 1200


def test_normalize_tasks_strict_mode_reports_missing_experiment_fields(tmp_path: Path) -> None:
    manifest = tmp_path / "skillsbench.jsonl"
    manifest.write_text('{"id": "bad", "prompt": "Do something."}\n')

    with pytest.raises(ValueError, match="missing metadata.repo_path"):
        normalize_tasks(manifest, strict=True)


def test_load_skillsbench_task_directories_converts_repo_layout(tmp_path: Path) -> None:
    task_dir = tmp_path / "skillsbench" / "tasks" / "demo-task"
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True)
    (task_dir / "instruction.md").write_text("Create the expected output file.")
    (tests_dir / "test.sh").write_text("#!/bin/bash\npytest /tests/test_outputs.py\n")
    (tests_dir / "test_outputs.py").write_text("def test_ok():\n    assert True\n")
    (task_dir / "task.toml").write_text(
        """
version = "1.0"

[metadata]
difficulty = "medium"
category = "software"
tags = ["python", "testing"]

[verifier]
timeout_sec = 900.0

[agent]
timeout_sec = 600.0
"""
    )

    tasks = load_skillsbench_task_directories(tmp_path / "skillsbench")

    assert len(tasks) == 1
    assert tasks[0].task_id == "demo-task"
    assert tasks[0].family == "software"
    assert tasks[0].instruction == "Create the expected output file."
    assert tasks[0].tags == ["python", "testing"]
    assert tasks[0].metadata["repo_path"] == str(task_dir.resolve())
    assert tasks[0].metadata["verifier_command"] == "bash tests/test.sh"
    assert tasks[0].metadata["timeout_seconds"] == 900
    assert "tests/test_outputs.py" in tasks[0].acceptance_criteria[-1]


# SkillsBench adapter

import sys
from pathlib import Path

from skillrevise.core.artifacts import ArtifactStore
from skillrevise.core.metrics import trace_outcome_score
from skillrevise.core.models import TaskSpec, TrajectoryEvent
from skillrevise.benchmarks.skillsbench_adapter import (
    CommandAgentHarness,
    HarnessExecution,
    SkillsBenchAgentAdapter,
    _bypass_proxy_enabled,
    _without_proxy_env,
)
from skillrevise.benchmarks.verifier import CommandVerifier, VerifierResult


class FakeHarness:
    def execute(self, task, workspace, skill_path, run_dir):
        assert workspace.exists()
        if skill_path is not None:
            assert skill_path.exists()
        return HarnessExecution(
            status="success",
            tokens=123,
            tool_calls=4,
            steps=5,
            latency_seconds=1.5,
            outcome_summary="harness ok",
            events=[TrajectoryEvent(step_index=1, kind="tool", summary="ran tool")],
            metadata={"source": "fake"},
            stdout="hello",
            stderr="",
        )


class FakeVerifier:
    def verify(self, workspace, task):
        return VerifierResult(success=True, summary="verified", exit_code=0)


class FailingVerifier:
    def __init__(self):
        self.calls = 0

    def verify(self, workspace, task):
        self.calls += 1
        return VerifierResult(success=False, summary="rejected", exit_code=1)


class UnexpectedVerifier:
    def verify(self, workspace, task):
        raise AssertionError("independent verifier should have been skipped")


class RewardOnlyHarness:
    def execute(self, task, workspace, skill_path, run_dir):
        return HarnessExecution(
            status="success",
            tokens=10,
            tool_calls=2,
            steps=3,
            latency_seconds=1.0,
            outcome_summary="Harness returned a reward without a verification receipt.",
            events=[TrajectoryEvent(step_index=1, kind="tool", summary="ran agent")],
            metadata={"reward": 0.0, "result_path": str(run_dir / "result.json")},
            stdout="",
            stderr="",
        )


class InflatedRewardHarness(RewardOnlyHarness):
    def execute(self, task, workspace, skill_path, run_dir):
        execution = super().execute(task, workspace, skill_path, run_dir)
        execution.metadata["reward"] = 1.0
        return execution


class SelfVerifiedHarness:
    def execute(self, task, workspace, skill_path, run_dir):
        return HarnessExecution(
            status="success",
            tokens=10,
            tool_calls=2,
            steps=3,
            latency_seconds=1.0,
            outcome_summary="Harness and embedded verifier completed.",
            events=[TrajectoryEvent(step_index=1, kind="tool", summary="ran agent")],
            metadata={
                "self_verification": {
                    "schema_version": "skillrevise.self-verification.v1",
                    "validated": True,
                    "task_id": task.task_id,
                    "success": True,
                    "exit_code": 0,
                    "summary": "embedded verifier accepted",
                    "verifier": "fake-embedded-verifier",
                }
            },
            stdout="",
            stderr="",
        )


class TamperingSelfVerifiedHarness(SelfVerifiedHarness):
    def execute(self, task, workspace, skill_path, run_dir):
        (workspace / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
        return super().execute(task, workspace, skill_path, run_dir)


class CacheCreatingSelfVerifiedHarness(SelfVerifiedHarness):
    def execute(self, task, workspace, skill_path, run_dir):
        cache = workspace / "tests" / "__pycache__"
        cache.mkdir()
        (cache / "test.cpython-311.pyc").write_bytes(b"generated cache")
        return super().execute(task, workspace, skill_path, run_dir)


def test_skillsbench_adapter_materializes_workspace_and_writes_artifacts(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("demo")

    adapter = SkillsBenchAgentAdapter(
        harness=FakeHarness(),
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        verifier=FakeVerifier(),
    )
    task = TaskSpec(
        task_id="task-y",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"repo_path": str(repo)},
    )

    trace = adapter.run(task, None)
    assert trace.success is True
    assert trace.tokens == 123
    assert any(event.kind == "verifier" for event in trace.events)


def test_skillsbench_adapter_can_disable_separate_verifier(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("demo")

    adapter = SkillsBenchAgentAdapter(
        harness=SelfVerifiedHarness(),
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        verifier=UnexpectedVerifier(),
        disable_verifier=True,
    )
    task = TaskSpec(
        task_id="task-no-verifier",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"repo_path": str(repo)},
    )

    trace = adapter.run(task, None)
    assert trace.success is True
    assert trace.metadata["verification_source"] == "harness_self_verification"
    assert trace.metadata["verifier"]["metadata"]["validated"] is True
    assert any(event.kind == "verifier" for event in trace.events)


def test_independent_verifier_takes_precedence_over_harness_receipt(tmp_path: Path) -> None:
    verifier = FailingVerifier()
    adapter = SkillsBenchAgentAdapter(harness=SelfVerifiedHarness(), verifier=verifier)
    task = TaskSpec(
        task_id="conflicting-verifiers",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    trace = adapter.run(task, None)

    assert verifier.calls == 1
    assert trace.success is False
    assert trace.metadata["verification_source"] == "independent"
    assert trace.metadata["reward"] == 0.0


def test_harbor_manifest_command_is_not_treated_as_an_exit_code_verdict(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    adapter = SkillsBenchAgentAdapter(harness=FakeHarness())
    task = TaskSpec(
        task_id="harbor-task",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={
            "repo_path": str(repo),
            "verifier_command": "true",
            "verifier_protocol": "harbor-reward-file",
            "verifier_reward_path": "/logs/verifier/reward.txt",
        },
    )

    trace = adapter.run(task, None)

    assert trace.success is False
    assert trace.metadata["verification_source"] == "missing"
    assert trace.metadata["evaluation_valid"] is False


def test_unknown_manifest_verifier_protocol_fails_closed(tmp_path: Path) -> None:
    adapter = SkillsBenchAgentAdapter(harness=FakeHarness())
    task = TaskSpec(
        task_id="unknown-verifier-protocol",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"verifier_command": "true", "verifier_protocol": "unknown"},
    )

    trace = adapter.run(task, None)

    assert trace.success is False
    assert trace.metadata["verification_source"] == "missing"
    assert trace.metadata["evaluation_valid"] is False


def test_harbor_verification_fails_closed_when_agent_changes_verifier_assets(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test.sh").write_text("#!/bin/sh\nexit 1\n")
    adapter = SkillsBenchAgentAdapter(
        harness=TamperingSelfVerifiedHarness(),
        disable_verifier=True,
    )
    task = TaskSpec(
        task_id="tamper-task",
        family="demo",
        instruction="Do Y without changing the verifier.",
        acceptance_criteria=["Pass"],
        metadata={
            "repo_path": str(repo),
            "verifier_command": "bash tests/test.sh",
            "verifier_protocol": "harbor-reward-file",
        },
    )

    trace = adapter.run(task, None)

    assert trace.success is False
    assert trace.metadata["evaluation_valid"] is False
    assert trace.metadata["verification_source"] == "verifier_asset_integrity"
    assert trace.metadata["verifier_assets_intact"] is False


def test_harbor_verifier_integrity_allows_generated_python_cache(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    adapter = SkillsBenchAgentAdapter(
        harness=CacheCreatingSelfVerifiedHarness(),
        disable_verifier=True,
    )
    task = TaskSpec(
        task_id="cache-task",
        family="demo",
        instruction="Do Y.",
        acceptance_criteria=["Pass"],
        metadata={
            "repo_path": str(repo),
            "verifier_command": "bash tests/test.sh",
            "verifier_protocol": "harbor-reward-file",
        },
    )

    trace = adapter.run(task, None)

    assert trace.success is True
    assert trace.metadata["evaluation_valid"] is True
    assert trace.metadata["verifier_assets_intact"] is True


def test_skillsbench_adapter_does_not_trust_reward_or_result_path_as_verification(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("demo")

    verifier = FailingVerifier()
    adapter = SkillsBenchAgentAdapter(
        harness=RewardOnlyHarness(),
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        verifier=verifier,
    )
    task = TaskSpec(
        task_id="task-benchflow",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"repo_path": str(repo)},
    )

    trace = adapter.run(task, None)

    assert trace.success is False
    assert trace.metadata["reward"] == 0.0
    assert trace.metadata["verification_source"] == "independent"
    assert verifier.calls == 1


def test_independent_verifier_overrides_inflated_harness_reward(tmp_path: Path) -> None:
    adapter = SkillsBenchAgentAdapter(
        harness=InflatedRewardHarness(),
        verifier=FailingVerifier(),
    )
    task = TaskSpec(
        task_id="inflated-reward",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    trace = adapter.run(task, None)

    assert trace.success is False
    assert trace.metadata["reward"] == 0.0
    assert trace.metadata["reward_source"] == "independent"


def test_reward_or_result_path_cannot_disable_independent_verification(tmp_path: Path) -> None:
    adapter = SkillsBenchAgentAdapter(
        harness=RewardOnlyHarness(),
        verifier=UnexpectedVerifier(),
        disable_verifier=True,
    )
    task = TaskSpec(
        task_id="unvalidated-self-check",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    trace = adapter.run(task, None)

    assert trace.success is False
    assert trace.status == "failure"
    assert trace.metadata["verification_source"] == "missing"
    assert "validated self-verification receipt" in trace.outcome_summary


def test_skillsbench_adapter_fails_when_no_verifier_or_receipt_exists(tmp_path: Path) -> None:
    adapter = SkillsBenchAgentAdapter(harness=FakeHarness())
    task = TaskSpec(
        task_id="unverified-task",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    trace = adapter.run(task, None)

    assert trace.success is False
    assert trace.status == "failure"
    assert trace.metadata["verification_source"] == "missing"
    assert trace.metadata["verifier"]["exit_code"] == -1
    assert trace.metadata["evaluation_valid"] is False
    assert trace_outcome_score(trace) is None


def test_failed_harness_cannot_be_overridden_by_successful_verifier(tmp_path: Path) -> None:
    class FailedHarness(FakeHarness):
        def execute(self, task, workspace, skill_path, run_dir):
            execution = super().execute(task, workspace, skill_path, run_dir)
            execution.status = "failure"
            return execution

    adapter = SkillsBenchAgentAdapter(harness=FailedHarness(), verifier=FakeVerifier())
    task = TaskSpec(
        task_id="failed-harness",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    trace = adapter.run(task, None)

    assert trace.success is False
    assert trace.status == "failure"
    assert trace.metadata["verifier"]["success"] is True


def test_nonzero_harness_exit_is_invalid_and_retryable_even_with_verifier_result(
    tmp_path: Path,
) -> None:
    class CrashedHarness(FakeHarness):
        def execute(self, task, workspace, skill_path, run_dir):
            execution = super().execute(task, workspace, skill_path, run_dir)
            execution.status = "failure"
            execution.return_code = 7
            execution.metadata["harness_return_code"] = 7
            return execution

    adapter = SkillsBenchAgentAdapter(harness=CrashedHarness(), verifier=FailingVerifier())
    task = TaskSpec(
        task_id="crashed-harness",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    trace = adapter.run(task, None)

    assert trace.success is False
    assert trace.metadata["evaluation_valid"] is False
    assert trace.metadata["evaluation_retryable"] is True
    assert trace_outcome_score(trace) is None


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group behavior")
def test_command_agent_harness_returns_timeout_execution(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    child_pid_path = tmp_path / "child.pid"
    script = (
        "import pathlib, subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)']); "
        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(child.pid)); "
        "print('starting harness', flush=True); "
        "print('harness stderr', file=sys.stderr, flush=True); "
        "time.sleep(30)"
    )
    harness = CommandAgentHarness(
        [sys.executable, "-c", script],
        env={
            "SKILL_REVISE_TIMEOUT_GRACE_SECONDS": "0",
            "SKILL_REVISE_OUTER_TIMEOUT_EXTRA_SECONDS": "0",
        },
    )
    task = TaskSpec(
        task_id="timeout-task",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"timeout_seconds": 1},
    )

    execution = harness.execute(task, workspace, None, run_dir)

    assert execution.status == "timeout"
    assert execution.metadata["timed_out"] is True
    assert execution.metadata["outer_timeout_seconds"] == 1
    assert execution.return_code == 124
    assert execution.metadata["harness_return_code"] == 124
    assert "Harness timed out after 1 seconds." in execution.outcome_summary
    assert "starting harness" in execution.stdout
    assert "harness stderr" in execution.stderr
    child_pid = int(child_pid_path.read_text())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and _pid_exists(child_pid):
        time.sleep(0.05)
    assert not _pid_exists(child_pid)


@pytest.mark.skipif(os.name != "posix", reason="POSIX timeout behavior")
def test_command_agent_harness_ignores_partial_trace_after_timeout(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    script = (
        "import os, pathlib, time; "
        "pathlib.Path(os.environ['SKILL_REVISE_TRACE_PATH']).write_text('{\"status\":'); "
        "time.sleep(30)"
    )
    harness = CommandAgentHarness(
        [sys.executable, "-c", script],
        env={
            "SKILL_REVISE_TIMEOUT_GRACE_SECONDS": "0",
            "SKILL_REVISE_OUTER_TIMEOUT_EXTRA_SECONDS": "0",
        },
    )
    task = TaskSpec(
        task_id="timeout-partial-trace",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"timeout_seconds": 1},
    )

    execution = harness.execute(task, workspace, None, run_dir)

    assert execution.status == "timeout"
    assert execution.metadata["harness_trace_ignored_after_timeout"] is True
    assert execution.return_code == 124


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_command_agent_harness_uses_task_timeout_over_stale_environment(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    script = (
        "import json, os; "
        "json.dump({'status': 'success', 'success': True, 'tokens': 0, "
        "'tool_calls': 0, 'steps': 0, 'events': [], "
        "'outcome_summary': os.environ['SKILL_REVISE_TIMEOUT'] + '/' + "
        "os.environ['SKILL_HARNESS_TIMEOUT']}, "
        "open(os.environ['SKILL_REVISE_TRACE_PATH'], 'w'))"
    )
    harness = CommandAgentHarness(
        [sys.executable, "-c", script],
        env={
            "SKILL_REVISE_TIMEOUT": "999",
            "SKILL_HARNESS_TIMEOUT": "998",
            "SKILL_REVISE_TIMEOUT_GRACE_SECONDS": "1",
            "SKILL_REVISE_OUTER_TIMEOUT_EXTRA_SECONDS": "2",
        },
    )
    task = TaskSpec(
        task_id="task-timeout-contract",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"timeout_seconds": 7},
    )

    execution = harness.execute(task, workspace, None, run_dir)

    assert execution.outcome_summary == "7/7"
    assert execution.metadata["task_timeout_seconds"] == 7
    assert execution.metadata["timeout_grace_seconds"] == 1
    assert execution.metadata["outer_timeout_extra_seconds"] == 2
    assert execution.metadata["outer_timeout_seconds"] == 10


def test_command_agent_harness_uses_measured_latency_and_preserves_provider_latency(
    tmp_path: Path,
) -> None:
    script = (
        "import json, os; "
        "json.dump({'status': 'success', 'success': True, 'tokens': 0, "
        "'tool_calls': 0, 'steps': 0, 'events': [], 'latency_seconds': 9999.0}, "
        "open(os.environ['SKILL_REVISE_TRACE_PATH'], 'w'))"
    )
    adapter = SkillsBenchAgentAdapter(
        harness=CommandAgentHarness([sys.executable, "-c", script]),
        verifier=FakeVerifier(),
    )
    task = TaskSpec(
        task_id="measured-latency",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    trace = adapter.run(task, None)

    assert trace.latency_seconds < 5.0
    assert trace.latency_seconds != 9999.0
    assert trace.metadata["provider_reported_latency_seconds"] == 9999.0


@pytest.mark.parametrize(
    "trace_fields",
    [
        {"status": "success", "success": False},
        {"status": "failure", "success": True},
    ],
)
def test_command_agent_harness_honors_trace_failure_despite_exit_zero(
    tmp_path: Path,
    trace_fields: dict[str, object],
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    script = (
        "import json, os; "
        f"json.dump({dict(trace_fields, events=[])!r}, "
        "open(os.environ['SKILL_REVISE_TRACE_PATH'], 'w'))"
    )
    harness = CommandAgentHarness([sys.executable, "-c", script])
    task = TaskSpec(
        task_id="reported-failure",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"timeout_seconds": 1},
    )

    execution = harness.execute(task, workspace, None, run_dir)

    assert execution.return_code == 0
    assert execution.metadata["harness_return_code"] == 0
    assert execution.status == "failure"


def test_command_agent_harness_nonzero_exit_cannot_be_overridden_by_trace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    script = (
        "import json, os, sys; "
        "json.dump({'status': 'success', 'success': True, 'events': []}, "
        "open(os.environ['SKILL_REVISE_TRACE_PATH'], 'w')); "
        "sys.exit(7)"
    )
    harness = CommandAgentHarness([sys.executable, "-c", script])
    task = TaskSpec(
        task_id="nonzero-harness",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"timeout_seconds": 1},
    )

    execution = harness.execute(task, workspace, None, run_dir)

    assert execution.status == "failure"
    assert execution.return_code == 7
    assert execution.metadata["harness_return_code"] == 7


@pytest.mark.parametrize(
    "invalid_field,invalid_value",
    [("tokens", -1), ("tool_calls", True), ("steps", 1.5), ("latency_seconds", float("nan"))],
)
def test_command_agent_harness_marks_invalid_cost_fields_for_retry(
    tmp_path: Path, invalid_field: str, invalid_value: object
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    payload = {
        "status": "success",
        "success": True,
        "tokens": 1,
        "tool_calls": 1,
        "steps": 1,
        "latency_seconds": 1.0,
        "events": [],
        invalid_field: invalid_value,
    }
    serialized_payload = json.dumps(payload)
    script = (
        "import json, os; "
        f"json.dump(json.loads({serialized_payload!r}), "
        "open(os.environ['SKILL_REVISE_TRACE_PATH'], 'w'))"
    )
    harness = CommandAgentHarness([sys.executable, "-c", script])
    task = TaskSpec(
        task_id="invalid-cost",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    execution = harness.execute(task, workspace, None, run_dir)

    assert execution.status == "failure"
    assert execution.tokens == 0
    assert execution.tool_calls == 0
    assert execution.steps == 0
    assert "Harness trace fields are invalid" in execution.outcome_summary
    assert "harness_trace_status_error" in execution.metadata


@pytest.mark.parametrize(
    "invalid_field,invalid_value",
    [("events", {}), ("metadata", []), ("outcome_summary", 7)],
)
def test_command_agent_harness_marks_other_malformed_fields_for_retry(
    tmp_path: Path, invalid_field: str, invalid_value: object
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    payload = {
        "status": "success",
        "success": True,
        "tokens": 1,
        "tool_calls": 1,
        "steps": 1,
        "events": [],
        "metadata": {},
        "outcome_summary": "done",
        invalid_field: invalid_value,
    }
    serialized_payload = json.dumps(payload)
    script = (
        "import json, os; "
        f"json.dump(json.loads({serialized_payload!r}), "
        "open(os.environ['SKILL_REVISE_TRACE_PATH'], 'w'))"
    )
    harness = CommandAgentHarness([sys.executable, "-c", script])
    task = TaskSpec(
        task_id="invalid-trace-field",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    execution = harness.execute(task, workspace, None, run_dir)

    assert execution.status == "failure"
    assert execution.metadata["harness_trace_status_error"].startswith(
        "Harness trace fields are invalid"
    )


def test_command_verifier_timeout_returns_failure_receipt(tmp_path: Path, monkeypatch) -> None:
    signals = []

    class TimedOutProcess:
        pid = 4321
        returncode = -9

        def __init__(self):
            self.communicate_calls = 0

        def communicate(self, *, timeout):
            self.communicate_calls += 1
            if self.communicate_calls == 1:
                raise subprocess.TimeoutExpired(
                    ["fake-verifier"], timeout, output="partial", stderr="late"
                )
            if self.communicate_calls == 2:
                raise subprocess.TimeoutExpired(
                    ["fake-verifier"], timeout, output="partial+term", stderr="late+term"
                )
            return "partial+term+kill", "late+term+kill"

        def terminate(self):
            signals.append("terminate")

        def kill(self):
            signals.append("kill")

    def popen(*args, **kwargs):
        if os.name == "posix":
            assert kwargs["start_new_session"] is True
        return TimedOutProcess()

    monkeypatch.setattr("skillrevise.benchmarks.verifier.subprocess.Popen", popen)
    monkeypatch.setattr(
        "skillrevise.benchmarks.verifier.os.killpg",
        lambda pid, sig: signals.append((pid, sig)),
        raising=False,
    )
    verifier = CommandVerifier(["fake-verifier"], timeout_seconds=7)
    task = TaskSpec(
        task_id="verifier-timeout",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    result = verifier.verify(tmp_path, task)

    assert result.success is False
    assert result.exit_code == 124
    assert result.stdout == "partial+term+kill"
    assert result.stderr == "late+term+kill"
    assert result.metadata == {"timed_out": True, "timeout_seconds": 7, "return_code": 124}
    if os.name == "posix":
        assert signals == [(4321, signal.SIGTERM), (4321, signal.SIGKILL)]
    else:
        assert signals == ["terminate", "kill"]


def test_command_verifier_does_not_inherit_provider_secrets(tmp_path: Path, monkeypatch) -> None:
    captured = {}

    def run(argv, *, cwd, env, timeout):
        captured.update(env)
        return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.setenv("SKILL_REVISE_REVISION_LLM_API_KEY", "must-not-leak-either")
    monkeypatch.setattr("skillrevise.benchmarks.verifier._run_external_command", run)
    verifier = CommandVerifier(["fake-verifier"], env={"SAFE_TEST_VALUE": "allowed"})
    task = TaskSpec(
        task_id="verifier-env",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
    )

    result = verifier.verify(tmp_path, task)

    assert result.success is True
    assert captured["SAFE_TEST_VALUE"] == "allowed"
    assert captured["SKILL_REVISE_TASK_ID"] == "verifier-env"
    assert "OPENAI_API_KEY" not in captured
    assert "SKILL_REVISE_REVISION_LLM_API_KEY" not in captured


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _make_git_repo(repo: Path) -> tuple[str, str]:
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "value.txt").write_text("first")
    _git(repo, "add", "value.txt")
    _git(
        repo,
        "-c",
        "user.name=Release Test",
        "-c",
        "user.email=release@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "first",
    )
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "value.txt").write_text("second")
    _git(repo, "add", "value.txt")
    _git(
        repo,
        "-c",
        "user.name=Release Test",
        "-c",
        "user.email=release@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "second",
    )
    return first, _git(repo, "rev-parse", "HEAD")


def test_adapter_checks_out_and_records_requested_commit_in_copied_workspace(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    first, _ = _make_git_repo(repo)
    adapter = SkillsBenchAgentAdapter(
        harness=FakeHarness(),
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        verifier=FakeVerifier(),
    )
    task = TaskSpec(
        task_id="pinned-task",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"repo_path": str(repo), "commit": first},
    )

    trace = adapter.run(task, None)

    assert trace.success is True
    assert trace.metadata["workspace_commit"] == first
    assert Path(trace.metadata["workspace"]) != repo


def test_copy_workspace_false_refuses_commit_mismatch_without_checkout(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    first, second = _make_git_repo(repo)
    adapter = SkillsBenchAgentAdapter(
        harness=FakeHarness(),
        verifier=FakeVerifier(),
        copy_workspace=False,
    )
    task = TaskSpec(
        task_id="source-checkout",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"repo_path": str(repo), "commit": first},
    )

    with pytest.raises(RuntimeError, match="refusing to modify the source checkout"):
        adapter.run(task, None)

    assert _git(repo, "rev-parse", "HEAD") == second


def test_pinned_copy_from_linked_worktree_does_not_mutate_source_git_state(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    first, second = _make_git_repo(repo)
    linked = tmp_path / "linked"
    _git(repo, "worktree", "add", "--detach", str(linked), second)
    source_head_before = _git(linked, "rev-parse", "HEAD")
    source_status_before = _git(linked, "status", "--porcelain")
    adapter = SkillsBenchAgentAdapter(
        harness=FakeHarness(),
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        verifier=FakeVerifier(),
    )
    task = TaskSpec(
        task_id="linked-pinned-task",
        family="demo",
        instruction="Do Y",
        acceptance_criteria=["Pass"],
        metadata={"repo_path": str(linked), "commit": first},
    )

    trace = adapter.run(task, None)

    assert trace.metadata["workspace_commit"] == first
    assert _git(linked, "rev-parse", "HEAD") == source_head_before == second
    assert _git(linked, "status", "--porcelain") == source_status_before == ""


def test_proxy_bypass_strips_proxy_environment() -> None:
    env = {
        "SKILL_REVISE_BYPASS_PROXY": "1",
        "HTTPS_PROXY": "http://proxy.example",
        "http_proxy": "http://proxy.example",
        "OPENAI_API_KEY": "keep",
    }

    cleaned = _without_proxy_env(env)

    assert _bypass_proxy_enabled(env)
    assert "HTTPS_PROXY" not in cleaned
    assert "http_proxy" not in cleaned
    assert cleaned["OPENAI_API_KEY"] == "keep"
    assert cleaned["SKILL_REVISE_BYPASS_PROXY"] == "1"
