"""Check explicit calibration/evaluation membership without executing a model.

Disjoint identifiers are a necessary check, not evidence of semantic independence
or of when a memory was frozen. The caller supplies the relevant complete files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _task_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        keys = [key for key in ("tasks", "results") if key in payload]
        if len(keys) != 1:
            raise ValueError("Expected exactly one of tasks or results.")
        records = payload[keys[0]]
    else:
        records = payload
    if not isinstance(records, list) or not records:
        raise ValueError("Membership must contain a non-empty list of task records.")
    normalized = []
    seen: set[str] = set()
    for record in records:
        if isinstance(record, str):
            record = {"task_id": record}
        if not isinstance(record, dict):
            raise ValueError("Each membership record must be an object or task ID.")
        task_id = record.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Each membership record needs a non-empty task_id.")
        if task_id != task_id.strip():
            raise ValueError("Task identifiers must not have surrounding whitespace.")
        if task_id in seen:
            raise ValueError(f"Duplicate membership task_id: {task_id!r}.")
        seen.add(task_id)
        normalized.append(record)
    return normalized


def _identity_keys(record: dict[str, Any]) -> set[tuple[str, ...]]:
    keys = {("task", record["task_id"])}
    metadata = record.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Task metadata must be an object when supplied.")
    benchmark, raw_id = metadata.get("benchmark"), metadata.get("raw_case_id")
    if isinstance(benchmark, str) and benchmark and isinstance(raw_id, str) and raw_id:
        keys.add(("source", benchmark, raw_id))
    return keys


def _bank_task_references(payload: Any) -> set[str]:
    principles = payload.get("principles") if isinstance(payload, dict) else payload
    if not isinstance(principles, list):
        raise ValueError("Bank must contain a principles list.")
    references: set[str] = set()
    for principle in principles:
        if not isinstance(principle, dict):
            raise ValueError("Each principle must be an object.")
        episodes = principle.get("supporting_episodes", [])
        if not isinstance(episodes, list) or not all(isinstance(item, dict) for item in episodes):
            raise ValueError("supporting_episodes must be a list of objects.")
        for episode in episodes:
            task_id = episode.get("task_id")
            if isinstance(task_id, str) and task_id:
                references.add(task_id)
        provenance = principle.get("provenance", {})
        if not isinstance(provenance, dict):
            raise ValueError("Principle provenance must be an object.")
        task_id = provenance.get("created_from_episode")
        if isinstance(task_id, str) and task_id:
            references.add(task_id)
    return references


def check_split(calibration: Any, evaluation: Any, *, bank: Any = None) -> dict[str, Any]:
    """Compare listed IDs and, when available, benchmark-qualified raw case IDs."""
    calibration_records = _task_records(calibration)
    evaluation_records = _task_records(evaluation)
    index: dict[tuple[str, ...], set[str]] = {}
    for record in calibration_records:
        for key in _identity_keys(record):
            index.setdefault(key, set()).add(record["task_id"])
    overlaps: set[tuple[str, str]] = set()
    for record in evaluation_records:
        for key in _identity_keys(record):
            overlaps.update((task_id, record["task_id"]) for task_id in index.get(key, ()))
    references = _bank_task_references(bank) if bank is not None else set()
    evaluation_ids = {record["task_id"] for record in evaluation_records}
    bank_overlap = sorted(references & evaluation_ids)
    return {
        "status": "overlap_detected" if overlaps or bank_overlap else "disjoint_ids_only",
        "calibration_tasks": len(calibration_records),
        "evaluation_tasks": len(evaluation_records),
        "overlap_evaluation_tasks": len({pair[1] for pair in overlaps}),
        "overlap": [
            {"calibration_task_id": left, "evaluation_task_id": right}
            for left, right in sorted(overlaps)
        ],
        "bank_reference_ids": len(references) if bank is not None else None,
        "bank_evaluation_overlap": bank_overlap,
        "boundary": (
            "Checks supplied membership and explicit bank references only. "
            "Does not establish freeze timing, completeness, absence of unrecorded "
            "exposure, or semantic independence. Failed calibration attempts still "
            "count as exposure. Bank references may be opaque episode IDs."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--bank", type=Path, help="Optional bank provenance to check as well.")
    args = parser.parse_args(argv)
    try:
        bank = _read_json(args.bank) if args.bank else None
        if args.bank and not isinstance(bank, (dict, list)):
            raise ValueError("Bank must be a list or an object containing principles.")
        report = check_split(
            _read_json(args.calibration),
            _read_json(args.evaluation),
            bank=bank,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(f"Cannot check split: {exc}")
    print(json.dumps(report, indent=2))
    return 1 if report["status"] == "overlap_detected" else 0


if __name__ == "__main__":
    raise SystemExit(main())
