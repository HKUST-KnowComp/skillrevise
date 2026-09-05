import json
import shlex
import sys
import pytest
from argparse import Namespace

from skillrevise.cli import (
    _apply_ablation_condition,
    _apply_budget_override,
    _display_path,
    _execution_trace_from_json,
    _experiment_config,
    _filter_tasks,
    _load_baseline_trace_cache,
    _compact_summary_payload,
    _redacted_argv,
    _redacted_url,
    _resolve_llm_timeout,
    _resolve_utility_weights,
    main,
)
from skillrevise.core.models import ExecutionTrace, TaskSpec, TrajectoryEvent
from skillrevise.core.agents import MockAgentAdapter
from skillrevise.core.io import to_public_jsonable


def make_task(task_id: str, family: str) -> TaskSpec:
    return TaskSpec(task_id=task_id, family=family, instruction="Do it", acceptance_criteria=["Pass"])


def test_filter_tasks_by_id_family_and_limit() -> None:
    tasks = [make_task("a", "f1"), make_task("b", "f1"), make_task("c", "f2")]

    selected = _filter_tasks(tasks, task_ids=["a", "b"], families=["f1"], limit=1)

    assert [task.task_id for task in selected] == ["a"]


def test_filter_tasks_errors_when_empty() -> None:
    with pytest.raises(SystemExit, match="No tasks selected"):
        _filter_tasks([make_task("a", "f1")], task_ids=["missing"])


def test_apply_budget_override_updates_task_metadata() -> None:
    task = make_task("a", "f1")

    [updated] = _apply_budget_override([task], 120)

    assert updated.metadata["timeout_seconds"] == 120
    assert updated.metadata["budget_seconds"] == 120
    assert task.metadata == {}


def test_bundled_llm_outer_timeout_covers_internal_retry_budget(monkeypatch) -> None:
    monkeypatch.setattr(
        "skillrevise.cli.public_config_receipt",
        lambda: {
            "configured": True,
            "timeout_seconds": 10,
            "retry_attempts": 3,
            "retry_base_delay_seconds": 2.0,
        },
    )
    args = Namespace(
        llm_command="python -m skillrevise.llm.command",
        llm_timeout=None,
    )

    assert _resolve_llm_timeout(args) == 41

    args.llm_timeout = 40
    with pytest.raises(ValueError, match="worst-case retry budget"):
        _resolve_llm_timeout(args)


def test_compact_summary_includes_settings_and_full_result_path(tmp_path) -> None:
    full = tmp_path / "run.json"
    full.write_text('{"completed": false}')

    payload = _compact_summary_payload(
        {"successes": 1},
        experiment_config={"executor_id": "executor-v1"},
        completed=False,
        num_completed=1,
        num_expected=2,
        full_output=full,
    )

    assert payload["experiment_config"]["executor_id"] == "executor-v1"
    assert payload["full_run"] == full.name
    assert payload["num_completed"] == 1
    assert payload["num_expected"] == 2


def test_display_path_does_not_persist_external_parent_directories(tmp_path) -> None:
    external = tmp_path / "private" / "manifest.json"

    assert _display_path(external) == "manifest.json"


def test_public_task_receipt_redacts_host_paths_but_preserves_task_paths() -> None:
    task = TaskSpec(
        task_id="demo",
        family="demo",
        instruction="Write the answer to /root/output.txt.",
        acceptance_criteria=["/root/output.txt exists."],
        context={"problem_path": "/Users/private-user/alfworld/trial-1"},
        metadata={
            "repo_path": "/home/private-user/repos/demo",
            "artifacts_root": "/scratch/private-user/runs/secret-run",
            "verifier_reward_path": "/logs/verifier/reward.txt",
        },
    )

    receipt = to_public_jsonable(task)

    assert receipt["instruction"] == "Write the answer to /root/output.txt."
    assert receipt["acceptance_criteria"] == ["/root/output.txt exists."]
    assert receipt["context"]["problem_path"] == "trial-1"
    assert receipt["metadata"]["repo_path"] == "demo"
    assert receipt["metadata"]["artifacts_root"] == "secret-run"
    assert receipt["metadata"]["verifier_reward_path"] == "/logs/verifier/reward.txt"
    assert "private-user" not in json.dumps(receipt)


def test_public_task_receipt_redacts_external_absolute_reward_path() -> None:
    task = TaskSpec(
        task_id="demo",
        family="demo",
        instruction="Run the task.",
        acceptance_criteria=["Pass."],
        metadata={"verifier_reward_path": "/private/secret-run/reward.txt"},
    )

    receipt = to_public_jsonable(task)

    assert receipt["metadata"]["verifier_reward_path"] == "reward.txt"
    assert "secret-run" not in json.dumps(receipt)


def test_url_receipt_redacts_credentials_and_sensitive_query_values() -> None:
    value = _redacted_url("https://user:pass@example.com/v1?api_key=secret&mode=dense")

    assert value == "https://<redacted>@example.com/v1?api_key=%3Credacted%3E&mode=dense"
    assert "user" not in value
    assert "pass" not in value
    assert "secret" not in value


def test_url_receipt_handles_an_invalid_port_without_echoing_input() -> None:
    assert _redacted_url("https://example.com:not-a-port/v1?token=secret") == "<redacted-invalid-url>"


def test_command_receipt_redacts_inline_and_separate_secrets() -> None:
    argv = _redacted_argv("runner --api-key secret-value --token=another task.json")

    assert argv == ["runner", "--api-key", "<redacted>", "--token=<redacted>", "task.json"]
    assert "secret-value" not in argv
    assert "another" not in " ".join(argv)


def test_command_receipt_redacts_environment_assignments_and_url_credentials() -> None:
    argv = _redacted_argv(
        "API_KEY=secret runner https://user:pass@example.com/v1?token=hidden&mode=test"
    )

    assert argv == [
        "API_KEY=<redacted>",
        "runner",
        "https://<redacted>@example.com/v1?token=%3Credacted%3E&mode=test",
    ]
    assert "secret" not in " ".join(argv)
    assert "hidden" not in " ".join(argv)


def test_command_receipt_redacts_generic_keys_and_authorization_headers() -> None:
    argv = _redacted_argv(
        ["/Users/example/private/runner", "--key", "secret", "-H", "Authorization: Bearer hidden"]
    )

    assert argv == ["runner", "--key", "<redacted>", "-H", "<redacted>"]
    assert "secret" not in " ".join(argv)
    assert "hidden" not in " ".join(argv)


def test_command_receipt_redacts_absolute_paths_outside_home() -> None:
    argv = _redacted_argv(
        "/Volumes/private-tools/runner --config /private/secret-run/config.json "
        "--cache=/mnt/internal/embeddings.json"
    )

    assert argv == ["runner", "--config", "config.json", "--cache=embeddings.json"]
    assert "private-tools" not in " ".join(argv)
    assert "secret-run" not in " ".join(argv)
    assert "/mnt" not in " ".join(argv)


def test_cli_requires_explicit_execution_adapter() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["missing.json"])

    assert exc_info.value.code == 2


def test_cli_rejects_legacy_non_improving_stop_semantics() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["missing.json", "--mock", "--no-continue-after-non-improving-revision"])

    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    "option,value",
    [
        ("--utility-alpha", "nan"),
        ("--principle-semantic-weight", "-0.1"),
        ("--principle-rrf-k", "0"),
        ("--llm-timeout", "0"),
        ("--budget-seconds", "-1"),
        ("--max-heldout", "-1"),
    ],
)
def test_cli_rejects_invalid_numeric_protocol_values(option: str, value: str) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["missing.json", "--mock", option, value])

    assert exc_info.value.code == 2


def test_cli_unstructured_control_requires_matched_initial_skill() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["missing.json", "--mock", "--experiment-mode", "unstructured-repeated-revision"])

    assert exc_info.value.code == 2


def test_cli_component_ablation_requires_matched_initial_skill() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["missing.json", "--mock", "--ablation-condition", "no-diagnosis"])

    assert exc_info.value.code == 2


def test_cli_runs_unstructured_control_and_reports_terminal_candidate(tmp_path) -> None:
    tasks = tmp_path / "tasks.json"
    initial_skill = tmp_path / "v0.md"
    llm_script = tmp_path / "freeform_llm.py"
    output = tmp_path / "control.json"
    tasks.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "demo",
                        "family": "demo",
                        "instruction": "Inspect and verify the output.",
                        "acceptance_criteria": ["Verifier passes."],
                    }
                ]
            }
        )
    )
    initial_skill.write_text(
        "# Demo\n\n## Purpose\nDo the task.\n\n## When to Use\nUse for demo tasks.\n\n"
        "## Procedure\n- Inspect inputs.\n- Produce output.\n\n"
        "## Constraints / Pitfalls\n- Verify the result.\n"
    )
    llm_script.write_text(
        "print('''# Demo\\n\\n## Purpose\\nDo the task.\\n\\n## When to Use\\nUse for demo tasks."
        "\\n\\n## Procedure\\n- Inspect inputs.\\n- Produce output.\\n- Recheck output."
        "\\n\\n## Constraints / Pitfalls\\n- Verify the result.''')\n"
    )

    main(
        [
            str(tasks),
            "--mock",
            "--experiment-mode",
            "unstructured-repeated-revision",
            "--initial-skill",
            str(initial_skill),
            "--llm-command",
            shlex.join([sys.executable, str(llm_script)]),
            "--max-revisions",
            "1",
            "--output",
            str(output),
        ]
    )

    payload = json.loads(output.read_text())
    assert payload["experiment_config"]["experiment_mode"] == "unstructured-repeated-revision"
    assert payload["experiment_config"]["revision_mode"] == "llm-unstructured"
    assert payload["experiment_config"]["stop_on_success"] is False
    assert payload["experiment_config"]["unstructured_feedback_contract"] == {
        "accepted_sources": ["with_skill_verifier_events", "with_skill_outcome_summary"],
        "hidden_oracle_exclusion": "external_harness_responsibility",
    }
    assert payload["results"][0]["selected_skill"]["version"] == "v1"


def test_cli_writes_settings_without_scanning_the_dataset(tmp_path) -> None:
    tasks = tmp_path / "tasks.json"
    output = tmp_path / "run.json"
    tasks.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "demo",
                        "family": "demo",
                        "instruction": "Inspect and verify the output.",
                        "acceptance_criteria": ["Verifier passes."],
                    }
                ]
            }
        )
    )

    # A stale, unrelated checksum list must not prevent a normal development run.
    (tmp_path / "MANIFEST.sha256").write_text("old-and-invalid-manifest")
    (tmp_path / "local-notes.txt").write_text("A user may add files alongside tasks.")
    main([str(tasks), "--mock", "--max-revisions", "0", "--output", str(output)])

    payload = json.loads(output.read_text())
    config = payload["experiment_config"]
    assert payload["completed"] is True
    assert payload["num_completed"] == payload["num_expected"] == 1
    assert config["adapter_mode"] == "mock"
    assert config["mock_execution"] is True
    assert config["task_manifest"] == tasks.name
    assert config["task_ids"] == ["demo"]
    assert "sha256" not in json.dumps(config)
    assert config["max_heldout"] == 0
    assert payload["results"][0]["selected_evaluation"]["transfer_summary"] == {}


def test_full_run_checkpoints_completed_prefix_before_late_failure(tmp_path, monkeypatch) -> None:
    tasks = tmp_path / "tasks.json"
    output = tmp_path / "run.json"
    summary_output = tmp_path / "summary.json"
    tasks.write_text(
        json.dumps(
            {
                "tasks": [
                    {"task_id": "a", "family": "demo", "instruction": "A"},
                    {"task_id": "b", "family": "demo", "instruction": "B"},
                ]
            }
        )
    )
    base = MockAgentAdapter()

    class FailingSecondTaskAdapter:
        def run(self, task, skill):
            if task.task_id == "b":
                raise RuntimeError("late failure")
            return base.run(task, skill)

    monkeypatch.setattr(
        "skillrevise.cli.MockAgentAdapter", lambda: FailingSecondTaskAdapter()
    )

    with pytest.raises(RuntimeError, match="late failure"):
        main(
            [
                str(tasks),
                "--mock",
                "--max-revisions",
                "0",
                "--output",
                str(output),
                "--summary-output",
                str(summary_output),
            ]
        )

    payload = json.loads(output.read_text())
    compact = json.loads(summary_output.read_text())
    assert payload["completed"] is False
    assert payload["num_completed"] == 1
    assert payload["num_expected"] == 2
    assert payload["results"][0]["task"]["task_id"] == "a"
    assert compact["full_run"] == output.name


def test_cli_camera_ready_absorption_requires_llm_command(tmp_path) -> None:
    tasks = tmp_path / "tasks.json"
    tasks.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "demo",
                        "family": "demo",
                        "instruction": "Inspect and verify the output.",
                        "acceptance_criteria": ["Verifier passes."],
                    }
                ]
            }
        )
    )

    with pytest.raises(SystemExit) as exc_info:
        main([str(tasks), "--mock", "--enable-principle-absorption"])

    assert exc_info.value.code == 2


def test_cli_legacy_absorption_is_explicitly_named(tmp_path) -> None:
    tasks = tmp_path / "tasks.json"
    output = tmp_path / "run.json"
    tasks.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "demo",
                        "family": "demo",
                        "instruction": "Inspect and verify the output.",
                        "acceptance_criteria": ["Verifier passes."],
                    }
                ]
            }
        )
    )

    main(
        [
            str(tasks),
            "--mock",
            "--max-revisions",
            "0",
            "--enable-principle-absorption",
            "--principle-absorption-mode",
            "legacy-heuristic-demo",
            "--output",
            str(output),
        ]
    )

    config = json.loads(output.read_text())["experiment_config"]
    assert config["principle_absorption_mode"] == "legacy-heuristic-demo"


def test_resolve_utility_weights_applies_overrides() -> None:
    args = Namespace(
        utility_preset="success-only",
        utility_alpha=None,
        utility_beta=0.2,
        utility_gamma=0.3,
        utility_lambda=0.4,
    )

    weights = _resolve_utility_weights(args)

    assert weights.alpha == 1.0
    assert weights.beta == 0.2
    assert weights.gamma == 0.3
    assert weights.lam == 0.4


def test_experiment_config_prefers_principle_bank_names() -> None:
    args = Namespace(
        utility_preset="success-only",
        max_revisions=1,
        max_heldout=2,
        budget_seconds=None,
        repeat=1,
        author_mode="llm-principle-bank",
        diagnosis_mode="heuristic",
        revision_mode="llm-principle-bank",
        principle_bank="principles.json",
        principle_limit=4,
        enable_principle_absorption=True,
        principle_bank_output="updated.json",
        baseline_only=False,
        baseline_run=None,
        strict_llm=False,
        initial_skill=None,
    )
    weights = Namespace(alpha=1.0, beta=0.0, gamma=0.0, lam=0.0)

    config = _experiment_config(args, weights)

    assert config["principle_bank"] == "principles.json"
    assert config["principle_limit"] == 4
    assert config["enable_principle_absorption"] is True
    assert config["principle_bank_output"] == "updated.json"
    assert config["initial_skill"] is None
    assert config["logical_llm_call_contract"] == {
        "diagnosis_calls_per_diagnosed_round": 0,
        "revision_calls_per_generated_candidate": 1,
        "provider_retries_and_embedding_calls_are_separate": True,
    }


def test_experiment_config_discloses_optional_llm_diagnosis_call() -> None:
    args = Namespace(
        utility_preset="success-only",
        max_revisions=1,
        max_heldout=0,
        budget_seconds=None,
        repeat=1,
        author_mode="llm-principle-bank",
        diagnosis_mode="llm",
        revision_mode="llm-principle-bank",
        principle_bank=None,
        principle_limit=4,
        enable_principle_absorption=False,
        principle_bank_output=None,
        baseline_only=False,
        baseline_run=None,
        strict_llm=True,
        initial_skill=None,
    )
    weights = Namespace(alpha=1.0, beta=0.0, gamma=0.0, lam=0.0)

    config = _experiment_config(args, weights)

    assert config["logical_llm_call_contract"]["diagnosis_calls_per_diagnosed_round"] == 1
    assert config["logical_llm_call_contract"]["revision_calls_per_generated_candidate"] == 1


def test_experiment_config_uses_default_principle_limit() -> None:
    args = Namespace(
        utility_preset="success-only",
        max_revisions=1,
        max_heldout=None,
        budget_seconds=None,
        repeat=1,
        author_mode="llm-principle-bank",
        diagnosis_mode="heuristic",
        revision_mode="llm-principle-bank",
        principle_bank=None,
        principle_limit=None,
        enable_principle_absorption=False,
        principle_bank_output=None,
        baseline_only=False,
        baseline_run=None,
        strict_llm=False,
        initial_skill="skill_v0.md",
    )
    weights = Namespace(alpha=1.0, beta=0.0, gamma=0.0, lam=0.0)

    config = _experiment_config(args, weights)

    assert config["principle_bank"] is None
    assert config["principle_limit"] == 4
    assert config["initial_skill"] == "skill_v0.md"


def test_apply_ablation_condition_sets_factorial_flags() -> None:
    args = Namespace(
        ablation_condition="no-principle-memory-no-diagnosis",
        disable_principle_memory=False,
        diagnosis_mode="heuristic",
    )

    _apply_ablation_condition(args)

    assert args.disable_principle_memory is True
    assert args.diagnosis_mode == "none"


def test_experiment_config_records_ablation_flags() -> None:
    args = Namespace(
        ablation_condition="no-principle-memory",
        utility_preset="success-only",
        max_revisions=3,
        max_heldout=None,
        budget_seconds=None,
        repeat=1,
        author_mode="llm-principle-bank",
        diagnosis_mode="heuristic",
        revision_mode="llm-principle-bank",
        revision_ablation="no-execution-anchors",
        disable_principle_memory=True,
        principle_bank="principles.json",
        principle_limit=3,
        enable_principle_absorption=True,
        principle_bank_output=None,
        baseline_only=False,
        baseline_run=None,
        strict_llm=False,
        initial_skill=None,
    )
    weights = Namespace(alpha=1.0, beta=0.0, gamma=0.0, lam=0.0)

    config = _experiment_config(args, weights)

    assert config["ablation_condition"] == "no-principle-memory"
    assert config["revision_ablation"] == "no-execution-anchors"
    assert config["revision_removed_mechanism"] == "execution anchors"
    assert config["diagnosis_enabled"] is True
    assert config["principle_memory_enabled"] is False


def _baseline_config(executor_id: str = "executor-v1") -> dict:
    return {
        "task_manifest": "tasks.json",
        "manifest_kind": "generic",
        "adapter_mode": "external-command",
        "mock_execution": False,
        "executor_id": executor_id,
        "harness_argv": ["runner"],
        "verifier_argv": ["verify"],
        "disable_verifier": False,
        "evaluation_retry_attempts": 3,
        "budget_seconds": None,
    }


def _baseline_trace(task_id: str = "task-a") -> dict:
    return {
        "run_id": "run-a",
        "task_id": task_id,
        "skill_version": None,
        "success": False,
        "status": "failure",
        "started_at": "start",
        "ended_at": "end",
        "tokens": 12,
        "tool_calls": 3,
        "steps": 4,
        "latency_seconds": 5.5,
        "outcome_summary": "reward 0.5",
        "events": [{"step_index": 1, "kind": "tool", "summary": "ran"}],
        "metadata": {
            "reward": 0.5,
            "evaluation_valid": True,
            "repeat_index": 0,
            "evaluation_attempt": 1,
            "evaluation_retry_attempts": 1,
            "evaluation_retry_max_attempts": 3,
        },
    }


def test_load_baseline_trace_cache_reuses_compatible_no_skill_trace(tmp_path) -> None:
    path = tmp_path / "baseline.json"
    task = make_task("task-a", "demo")
    expected_config = _baseline_config()
    source_config = expected_config | {"baseline_only": True, "repeat": 1}
    path.write_text(
        json.dumps(
            {
                "experiment_config": source_config,
                "completed": True,
                "num_completed": 1,
                "num_expected": 1,
                "baseline_results": [
                    {
                        "task": to_public_jsonable(task),
                        "no_skill": _baseline_trace(),
                    }
                ]
            }
        )
    )

    traces = _load_baseline_trace_cache(
        path,
        expected_config=expected_config,
        expected_tasks=[task],
    )

    assert traces["task-a"].tokens == 12
    assert traces["task-a"].metadata["reward"] == 0.5
    assert traces["task-a"].events[0].kind == "tool"


def test_baseline_cache_reuses_selected_subset_without_hash_binding(tmp_path) -> None:
    path = tmp_path / "baseline.json"
    task = make_task("task-a", "demo")
    other = make_task("task-b", "demo")
    expected_config = _baseline_config()
    # Old hash receipts are tolerated. They are not part of compatibility checks.
    source_config = expected_config | {
        "baseline_only": True,
        "repeat": 1,
        "task_manifest": {"sha256": "old-manifest"},
        "implementation": {"implementation_sha256": "old-source"},
        "selected_task_contract": {"sha256": "old-task-set"},
        "workspace_input_binding": {"unbound_task_ids": ["task-a"]},
    }
    path.write_text(json.dumps({
        "experiment_config": source_config,
        "completed": True,
        "num_completed": 2,
        "num_expected": 2,
        "baseline_results": [
            {"task": to_public_jsonable(item), "no_skill": _baseline_trace(item.task_id)}
            for item in [task, other]
        ],
    }))

    traces = _load_baseline_trace_cache(
        path, expected_config=expected_config, expected_tasks=[task]
    )

    assert list(traces) == ["task-a"]


@pytest.mark.parametrize("command", [
    ["python", "-m", "my_harness"],
    ["uv", "run", "runner.py"],
    ["docker", "run", "my-harness:1"],
])
def test_baseline_cache_accepts_module_and_wrapper_commands(tmp_path, command) -> None:
    path = tmp_path / "baseline.json"
    task = make_task("task-a", "demo")
    config = _baseline_config() | {"harness_argv": command}
    path.write_text(json.dumps({
        "experiment_config": config | {"baseline_only": True, "repeat": 1},
        "completed": True,
        "num_completed": 1,
        "num_expected": 1,
        "baseline_results": [
            {"task": to_public_jsonable(task), "no_skill": _baseline_trace()},
        ],
    }))

    traces = _load_baseline_trace_cache(
        path, expected_config=config, expected_tasks=[task]
    )

    assert traces["task-a"].tokens == 12


def test_baseline_cache_rejects_changed_task_instruction(tmp_path) -> None:
    path = tmp_path / "baseline.json"
    task = make_task("task-a", "demo")
    config = _baseline_config()
    changed_task = to_public_jsonable(task) | {"instruction": "A different task"}
    path.write_text(json.dumps({
        "experiment_config": config | {"baseline_only": True, "repeat": 1},
        "completed": True,
        "num_completed": 1,
        "num_expected": 1,
        "baseline_results": [{"task": changed_task, "no_skill": _baseline_trace()}],
    }))

    with pytest.raises(SystemExit, match="task contract differs"):
        _load_baseline_trace_cache(
            path, expected_config=config, expected_tasks=[task]
        )


def test_baseline_cache_compares_the_public_task_contract_for_absolute_paths(tmp_path) -> None:
    path = tmp_path / "baseline.json"
    task = TaskSpec(
        task_id="task-a",
        family="demo",
        instruction="Do it",
        acceptance_criteria=["Pass"],
        metadata={"repo_path": "/Users/private-user/repos/example"},
    )
    expected_config = _baseline_config()
    path.write_text(
        json.dumps(
            {
                "experiment_config": expected_config | {"baseline_only": True, "repeat": 1},
                "completed": True,
                "num_completed": 1,
                "num_expected": 1,
                "baseline_results": [
                    {"task": to_public_jsonable(task), "no_skill": _baseline_trace()}
                ],
            }
        )
    )

    traces = _load_baseline_trace_cache(
        path,
        expected_config=expected_config,
        expected_tasks=[task],
    )

    assert traces["task-a"].task_id == "task-a"
    assert "private-user" not in path.read_text()


def test_baseline_cache_rejects_executor_mismatch(tmp_path) -> None:
    path = tmp_path / "baseline.json"
    task = make_task("task-a", "demo")
    source_config = _baseline_config("executor-a") | {"baseline_only": True, "repeat": 1}
    path.write_text(
        json.dumps(
            {
                "experiment_config": source_config,
                "completed": True,
                "num_completed": 1,
                "num_expected": 1,
                "baseline_results": [
                    {"task": to_public_jsonable(task), "no_skill": _baseline_trace()}
                ],
            }
        )
    )

    with pytest.raises(SystemExit, match="executor_id"):
        _load_baseline_trace_cache(
            path,
            expected_config=_baseline_config("executor-b"),
            expected_tasks=[task],
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("success", "false", "success must be a boolean"),
        ("tokens", True, "tokens must be a non-negative integer"),
        ("steps", -1, "steps must be a non-negative integer"),
        ("latency_seconds", float("nan"), "latency_seconds must be finite"),
        ("status", "unknown", "unsupported status"),
    ],
)
def test_external_baseline_trace_parser_rejects_invalid_types_and_ranges(field, value, message) -> None:
    trace = _baseline_trace()
    trace[field] = value

    with pytest.raises(ValueError, match=message):
        _execution_trace_from_json(trace)


def test_external_baseline_trace_parser_rejects_invalid_reward() -> None:
    trace = _baseline_trace()
    trace["metadata"]["reward"] = 1.5

    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        _execution_trace_from_json(trace)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("metadata", [], "metadata must be an object"),
        ("events", {}, "events must be a list"),
    ],
)
def test_external_baseline_trace_parser_requires_structured_metadata_and_events(field, value, message) -> None:
    trace = _baseline_trace()
    trace[field] = value

    with pytest.raises(ValueError, match=message):
        _execution_trace_from_json(trace)


def test_external_baseline_trace_parser_rejects_inconsistent_success_status() -> None:
    trace = _baseline_trace()
    trace["success"] = True

    with pytest.raises(ValueError, match="success and status are inconsistent"):
        _execution_trace_from_json(trace)


def test_cli_rejects_baseline_reuse_across_multiple_repeats() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "missing.json",
                "--mock",
                "--baseline-run",
                "baseline.json",
                "--executor-id",
                "mock-v1",
                "--repeat",
                "2",
            ]
        )

    assert exc_info.value.code == 2


def test_cli_requires_executor_identity_for_baseline_reuse() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["missing.json", "--mock", "--baseline-run", "baseline.json"])

    assert exc_info.value.code == 2


def test_external_harness_does_not_require_an_executor_label(tmp_path, monkeypatch) -> None:
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps({"tasks": [to_public_jsonable(make_task("a", "demo"))]}))
    output = tmp_path / "run.json"
    monkeypatch.setattr(
        "skillrevise.cli.SkillsBenchAgentAdapter", lambda **kwargs: MockAgentAdapter()
    )

    main([
        str(tasks), "--harness-command", "python -m my_harness",
        "--max-revisions", "0", "--output", str(output),
    ])

    config = json.loads(output.read_text())["experiment_config"]
    assert config["adapter_mode"] == "external-command"
    assert config["executor_id"] is None


@pytest.mark.parametrize(
    "ablation_args",
    [
        ["--revision-mode", "llm-freeform"],
        ["--diagnosis-mode", "none"],
        ["--disable-principle-memory"],
        ["--principle-limit", "0"],
    ],
)
def test_cli_requires_shared_initial_skill_for_direct_ablation_switches(ablation_args) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["missing.json", "--mock", *ablation_args])

    assert exc_info.value.code == 2


def test_unstructured_control_requires_v0_initial_version(tmp_path) -> None:
    initial_skill = tmp_path / "skill.md"
    initial_skill.write_text("# Skill\n")

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "missing.json",
                "--mock",
                "--experiment-mode",
                "unstructured-repeated-revision",
                "--initial-skill",
                str(initial_skill),
                "--initial-skill-version",
                "v7",
            ]
        )

    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    "control_args",
    [
        ["--diagnosis-mode", "none"],
        ["--experiment-mode", "unstructured-repeated-revision"],
    ],
)
def test_paper_controls_require_one_task_specific_initial_skill(tmp_path, control_args) -> None:
    tasks = tmp_path / "tasks.json"
    initial_skill = tmp_path / "v0.md"
    tasks.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": task_id,
                        "family": "demo",
                        "instruction": "Do it.",
                        "acceptance_criteria": ["Pass."],
                    }
                    for task_id in ("task-a", "task-b")
                ]
            }
        )
    )
    initial_skill.write_text("# Skill\n")

    with pytest.raises(SystemExit) as exc_info:
        main([str(tasks), "--mock", "--initial-skill", str(initial_skill), *control_args])

    assert exc_info.value.code == 2


def test_cli_baseline_only_uses_retry_runner(tmp_path, monkeypatch) -> None:
    tasks = tmp_path / "tasks.json"
    output = tmp_path / "baseline.json"
    tasks.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "demo",
                        "family": "demo",
                        "instruction": "Do it",
                        "acceptance_criteria": ["Pass"],
                    }
                ]
            }
        )
    )

    class FlakyBaselineAdapter:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, task, skill):
            assert skill is None
            self.calls += 1
            valid = self.calls > 1
            return ExecutionTrace(
                run_id=f"run-{self.calls}",
                task_id=task.task_id,
                skill_version=None,
                success=False,
                status="failure",
                started_at="start",
                ended_at="end",
                tokens=1,
                tool_calls=1 if valid else 0,
                steps=1 if valid else 0,
                latency_seconds=1.0,
                outcome_summary="retry",
                events=[TrajectoryEvent(step_index=1, kind="tool", summary="ran")] if valid else [],
                metadata={"reward": 0.0 if valid else None},
            )

    adapter = FlakyBaselineAdapter()
    monkeypatch.setattr("skillrevise.cli.MockAgentAdapter", lambda: adapter)

    main([str(tasks), "--mock", "--baseline-only", "--output", str(output)])

    payload = json.loads(output.read_text())
    trace = payload["baseline_results"][0]["no_skill"]
    assert adapter.calls == 2
    assert trace["metadata"]["evaluation_retry_attempts"] == 2
    assert trace["metadata"]["evaluation_retry_recovered"] is True
