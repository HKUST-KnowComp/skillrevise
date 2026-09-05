"""SCRIPTED TEST DOUBLE. No model calls; outputs are not experiment results."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path


INITIAL = """# Draft Artifact Workflow

## Purpose
Produce a structured artifact from the current input.

## When to Use
Use for a structured data transformation task.

## Procedure
- Read the input and produce the result.

## Constraints / Pitfalls
- Follow the current request.
"""

REVISED = """# Validated Artifact Workflow

## Purpose
Produce a structured artifact with explicit validation.

## When to Use
Use for structured data transformations with observable output constraints.

## Procedure
- Inspect the public input and output contract before transforming data.
- Compute each output field from the input view required by its contract.
- Reload the emitted artifact and validate its structure and all field semantics before finalizing.
- If validation fails, correct only the failed transformation and recheck all fields.

## Constraints / Pitfalls
- Preserve already-passing behavior and do not memorize instance-specific values.
- Do not claim success without checking the emitted artifact.
"""


def respond(prompt: str, purpose: str) -> str:
    if purpose == "skill_authoring":
        return INITIAL
    if purpose == "task_execution":
        # Deliberately force a repair opportunity, unless testing no-admission.
        if "Reload the emitted artifact" not in prompt and not os.environ.get("FIXTURE_ALWAYS_PASS"):
            return "{}"
        request = json.loads(prompt.split("REQUEST_JSON:\n", 1)[1])
        values = request["values"]
        return json.dumps({"sorted_unique": sorted(set(values)), "count": len(values), "sum": sum(values)})
    if purpose == "principle_absorption":
        return json.dumps({
            "trigger": "Observable execution evidence shows that a reusable workflow finalizes before validating a required artifact.",
            "repair": "Add an ordered pre-finalization checkpoint that reloads each emitted artifact and validates its task-declared requirements while preserving checks that already pass.",
            "guard": "Apply only when current evidence supports the same premature-finalization pattern; do not transfer instance identifiers, values, paths, answers, or non-observable checks.",
        })
    if purpose == "skill_revision":
        principle_ids = re.findall(r"^- Rank \d+: \[([^\]]+)\]", prompt, flags=re.MULTILINE)
        selected = [{
            "principle_id": principle_id,
            "why_selected": "The current output failed observable validation.",
            "failure_addressed": "The output schema does not match the required fields.",
            "induced_skill_operation": "Reload and validate the emitted artifact before finalizing.",
            "preserve_constraint": "Keep correct input handling and passing output checks.",
        } for principle_id in principle_ids[:3]]
        trace = {
            "verifier_contract": {
                "required_output_paths": [], "required_schemas": [], "numeric_thresholds": [],
                "pass_fail_assertions": ["The output satisfies the observable field contracts."],
            },
            "failure_ledger": {
                "failed_checks": ["Output schema matches the required fields."],
                "actual_behavior": "The model emitted an empty object.",
                "likely_cause": "The draft lacks an output validation checkpoint.",
                "failure_type": {"primary": "verification_gap", "secondary_tags": []},
            },
            "preserve_ledger": {"passed_checks": [], "successful_choices_to_keep": []},
            "selected_principles": selected,
            "ignored_principles": [{"principle_id": item, "reason": "Other selected rules suffice."} for item in principle_ids[3:]],
            "repeated_failure_escalation": {"triggered": False, "reason": "", "escalation_action": ""},
            "execution_anchors": [{
                "action": "Reload the emitted artifact and validate its fields.",
                "evidence": "Observable output checks pass.", "placement": "Before finalizing",
            }],
            "acceptance_signals": {
                "expected_utility_improvement": "Repair the failed validation.",
                "expected_failed_assertions_reduced": ["Output schema matches the required fields."],
                "preserve_risk": "low",
            },
        }
        return "REVISION_TRACE_JSON:\n```json\n" + json.dumps(trace) + "\n```\n\nREVISED_SKILL_MARKDOWN:\n" + REVISED
    raise ValueError(f"Unexpected fixture purpose: {purpose}")


if __name__ == "__main__":
    purpose = os.environ["SKILL_REVISE_REVISION_LLM_PURPOSE"]
    if os.environ.get("FIXTURE_CALL_LOG"):
        with Path(os.environ["FIXTURE_CALL_LOG"]).open("a", encoding="utf-8") as handle:
            handle.write(purpose + "\n")
    print(respond(sys.stdin.read(), purpose))
