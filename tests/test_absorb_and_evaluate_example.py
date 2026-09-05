from __future__ import annotations

import importlib.util
import json
import shlex
import sys
from pathlib import Path

import pytest

from skillrevise.cli import main
from skillrevise.benchmarks.calibration import check_split
from skillrevise.method.principles import PrincipleBank


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "absorb_and_evaluate"
SPEC = importlib.util.spec_from_file_location("example_harness", EXAMPLE / "harness.py")
HARNESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HARNESS)


def _common_args(tmp_path, monkeypatch):
    backend = shlex.join([sys.executable, str(ROOT / "tests" / "fixtures" / "calibration_llm.py")])
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("SKILL_REVISE_EXAMPLE_EXECUTOR_COMMAND", backend)
    monkeypatch.setenv("FIXTURE_CALL_LOG", str(tmp_path / "calls.txt"))
    monkeypatch.delenv("FIXTURE_ALWAYS_PASS", raising=False)
    return [
        "--harness-command", shlex.join([sys.executable, str(EXAMPLE / "harness.py")]),
        "--verifier-command", shlex.join([sys.executable, str(EXAMPLE / "harness.py"), "--verify"]),
        "--llm-command", backend,
        "--author-mode", "llm", "--diagnosis-mode", "heuristic",
        "--revision-mode", "llm-principle-bank", "--principle-retrieval", "bm25",
        "--utility-preset", "success-only", "--max-revisions", "3",
        "--max-heldout", "0", "--strict-llm",
    ]


def test_real_cli_absorbs_saves_reloads_and_keeps_evaluation_bank_frozen(tmp_path, monkeypatch) -> None:
    common = _common_args(tmp_path, monkeypatch)
    bank = tmp_path / "bank.json"
    calibration = tmp_path / "calibration.json"
    evaluation = tmp_path / "evaluation.json"
    original_empty_bank = (EXAMPLE / "empty_bank.json").read_bytes()
    main([
        str(EXAMPLE / "calibration_tasks.json"), *common,
        "--principle-bank", str(EXAMPLE / "empty_bank.json"),
        "--enable-principle-absorption", "--principle-absorption-mode", "llm",
        "--principle-bank-output", str(bank),
        "--artifacts-root", str(tmp_path / "calibration-artifacts"),
        "--output", str(calibration), "--summary-output", str(tmp_path / "calibration-summary.json"),
    ])
    calibration_result = json.loads(calibration.read_text())
    frozen = bank.read_bytes()
    loaded = PrincipleBank.from_json(bank)
    assert calibration_result["completed"] is True
    assert len(calibration_result["absorbed_principles"]) == len(loaded.principles) == 1
    principle_id = loaded.principles[0].principle_id
    assert loaded.principles[0].provenance["abstraction_mode"] == "llm"
    assert (EXAMPLE / "empty_bank.json").read_bytes() == original_empty_bank
    calls_before = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls_before.count("principle_absorption") == 1

    main([
        str(EXAMPLE / "evaluation_tasks.json"), *common,
        "--principle-bank", str(bank),
        "--artifacts-root", str(tmp_path / "evaluation-artifacts"),
        "--output", str(evaluation), "--summary-output", str(tmp_path / "evaluation-summary.json"),
    ])
    result = json.loads(evaluation.read_text())
    assert result["completed"] is True
    assert result["absorbed_principles"] == []
    assert bank.read_bytes() == frozen
    assert result["experiment_config"]["enable_principle_absorption"] is False
    selected = result["results"][0]
    assert selected["selected_skill"]["version"] == "v1"
    assert selected["selected_evaluation"]["with_skill"]["success"] is True
    assert selected["selected_skill"]["metadata"]["retrieved_principle_ids"] == [principle_id]
    assert selected["selected_skill"]["metadata"]["selected_principle_ids"] == [principle_id]
    calls_after = (tmp_path / "calls.txt").read_text().splitlines()[len(calls_before):]
    assert "skill_revision" in calls_after
    assert "principle_absorption" not in calls_after


def test_calibration_without_qualifying_repair_saves_an_empty_bank(tmp_path, monkeypatch) -> None:
    common = _common_args(tmp_path, monkeypatch)
    monkeypatch.setenv("FIXTURE_ALWAYS_PASS", "1")
    bank = tmp_path / "bank.json"
    main([
        str(EXAMPLE / "calibration_tasks.json"), *common,
        "--principle-bank", str(EXAMPLE / "empty_bank.json"),
        "--enable-principle-absorption", "--principle-absorption-mode", "llm",
        "--principle-bank-output", str(bank),
        "--artifacts-root", str(tmp_path / "artifacts"), "--output", str(tmp_path / "run.json"),
    ])
    assert PrincipleBank.from_json(bank).principles == []
    assert "principle_absorption" not in (tmp_path / "calls.txt").read_text().splitlines()


def test_example_membership_is_disjoint_and_inputs_differ() -> None:
    calibration = json.loads((EXAMPLE / "calibration_tasks.json").read_text())
    evaluation = json.loads((EXAMPLE / "evaluation_tasks.json").read_text())
    assert check_split(calibration, evaluation)["status"] == "disjoint_ids_only"
    assert (EXAMPLE / "tasks/calibration/request.json").read_bytes() != (EXAMPLE / "tasks/evaluation/request.json").read_bytes()


@pytest.mark.parametrize("output,success", [
    ('{"sorted_unique": [0, 1], "count": 3, "sum": 2}', True),
    ('{"sorted_unique": [0, true], "count": 3, "sum": 2}', False),
    ('{"sorted_unique": [0, 1], "count": 2, "sum": 1}', False),
    ('{"sorted_unique": [1, 0], "count": 3, "sum": 2}', False),
    ('{"sorted_unique": [0, 1], "count": 3, "sum": 2, "extra": 0}', False),
    ('{"sorted_unique": [0, 1], "count": 3.0, "sum": 2}', False),
    ('```json\n{}\n```', False),
    ('{}', False),
])
def test_example_checker_validates_the_model_output_without_answer_feedback(tmp_path, output, success) -> None:
    (tmp_path / "request.json").write_text('{"values": [1, 0, 1]}')
    (tmp_path / "result.json").write_text(output)
    actual_success, feedback = HARNESS.verify(tmp_path)
    assert actual_success is success
    assert "[0, 1]" not in feedback
    assert '"sum"' not in feedback


def test_example_checker_never_calls_the_executor(tmp_path, monkeypatch, capsys) -> None:
    (tmp_path / "request.json").write_text('{"values": []}')
    (tmp_path / "result.json").write_text('{"sorted_unique": [], "count": 0, "sum": 0}')
    monkeypatch.setenv("SKILL_REVISE_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(HARNESS, "execute", lambda *_: pytest.fail("Verifier attempted execution"))
    assert HARNESS.main(["--verify"]) == 0
    assert capsys.readouterr().out.startswith("PASS:")
