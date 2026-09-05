from __future__ import annotations

import json

import pytest

from skillrevise.benchmarks.calibration import check_split, main
from skillrevise.method.principles import PrincipleBank


def test_disjoint_identifiers_are_not_declared_verified() -> None:
    result = check_split({"tasks": ["train-1"]}, {"tasks": ["eval-1"]})
    assert result["status"] == "disjoint_ids_only"
    assert result["overlap"] == []
    assert result["bank_reference_ids"] is None
    assert "freeze timing" in result["boundary"]


def test_archived_failed_attempts_are_still_calibration_exposure() -> None:
    result = check_split(
        {"results": [{"task_id": "case-1", "returncode": 1}]},
        [{"task_id": "case-1"}, {"task_id": "case-2"}],
    )
    assert result["status"] == "overlap_detected"
    assert result["overlap_evaluation_tasks"] == 1


def test_raw_case_aliases_detect_renamed_bfcl_tasks() -> None:
    metadata = {"benchmark": "bfcl_v4", "raw_case_id": "simple_python_25"}
    result = check_split(
        [{"task_id": "calibration-alias", "metadata": metadata}],
        [{"task_id": "evaluation-alias", "metadata": metadata}],
    )
    assert result["overlap"] == [{
        "calibration_task_id": "calibration-alias", "evaluation_task_id": "evaluation-alias",
    }]


def test_same_id_and_source_alias_do_not_double_count() -> None:
    task = {"task_id": "one", "metadata": {"benchmark": "bfcl_v4", "raw_case_id": "one"}}
    assert len(check_split([task], [task])["overlap"]) == 1


def test_raw_case_aliases_are_benchmark_qualified() -> None:
    result = check_split(
        [{"task_id": "left", "metadata": {"benchmark": "a", "raw_case_id": "1"}}],
        [{"task_id": "right", "metadata": {"benchmark": "b", "raw_case_id": "1"}}],
    )
    assert result["status"] == "disjoint_ids_only"


@pytest.mark.parametrize("payload", [
    [], {}, {"tasks": [], "results": []}, {"tasks": {}}, [None], [{}],
    ["one", "one"], [" one"], [{"task_id": "one", "metadata": []}],
])
def test_invalid_membership_never_reports_disjoint(payload) -> None:
    with pytest.raises(ValueError):
        check_split(payload, ["other"])


def test_bank_provenance_can_expose_evaluation_even_with_disjoint_manifests() -> None:
    result = check_split(["train"], ["eval"], bank={"principles": [{
        "provenance": {"created_from_episode": "eval"},
        "supporting_episodes": [{"task_id": "eval"}, {"task_id": "train"}],
    }]})
    assert result["status"] == "overlap_detected"
    assert result["overlap"] == []
    assert result["bank_reference_ids"] == 2
    assert result["bank_evaluation_overlap"] == ["eval"]


@pytest.mark.parametrize("bank", [{}, {"principles": [None]}, {
    "principles": [{"supporting_episodes": "not-a-list"}],
}, {"principles": [{"provenance": []}]}])
def test_malformed_bank_does_not_silently_pass(bank) -> None:
    with pytest.raises(ValueError):
        check_split(["train"], ["eval"], bank=bank)


def test_cli_is_read_only_and_returns_nonzero_for_overlap(tmp_path, capsys) -> None:
    calibration = tmp_path / "calibration.json"
    evaluation = tmp_path / "evaluation.json"
    calibration.write_text(json.dumps({"results": [{"task_id": "one"}]}))
    evaluation.write_text(json.dumps({"tasks": ["one"]}))
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert main(["--calibration", str(calibration), "--evaluation", str(evaluation)]) == 1
    assert json.loads(capsys.readouterr().out)["overlap_evaluation_tasks"] == 1
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_cli_rejects_unreadable_input(tmp_path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--calibration", str(tmp_path / "missing"), "--evaluation", "missing"])
    assert exc.value.code == 2


def test_cli_rejects_explicit_null_bank(tmp_path) -> None:
    calibration = tmp_path / "calibration.json"
    evaluation = tmp_path / "evaluation.json"
    bank = tmp_path / "bank.json"
    calibration.write_text('["train"]')
    evaluation.write_text('["eval"]')
    bank.write_text("null")
    with pytest.raises(SystemExit) as exc:
        main(["--calibration", str(calibration), "--evaluation", str(evaluation), "--bank", str(bank)])
    assert exc.value.code == 2


def _legacy_principle():
    return {
        "principle_id": "legacy-domain-rule", "title": "Validate arguments",
        "trigger": "Arguments conflict with the observed schema.",
        "repair_rule": "Check arguments against the supplied schema.",
        "transfer_constraint": "Do not memorize instance-specific arguments.",
    }


def test_legacy_bank_trigger_alias_is_loadable_without_rewriting_source(tmp_path) -> None:
    path = tmp_path / "bank.json"
    raw = json.dumps({"principles": [_legacy_principle()]})
    path.write_text(raw)
    bank = PrincipleBank.from_json(path)
    assert bank.principles[0].trigger_evidence == _legacy_principle()["trigger"]
    assert path.read_text() == raw


@pytest.mark.parametrize("value", ["", None, 5])
def test_legacy_alias_does_not_hide_invalid_explicit_trigger_evidence(tmp_path, value) -> None:
    principle = dict(_legacy_principle(), trigger_evidence=value)
    path = tmp_path / "bank.json"
    path.write_text(json.dumps({"principles": [principle]}))
    with pytest.raises(ValueError, match="trigger_evidence"):
        PrincipleBank.from_json(path)
