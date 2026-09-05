"""Small text-only executor example with a separate deterministic verifier.

The model receives public input and optional skill text, not verifier code or
expected answers. Its response is stored verbatim; no generated code is run.
This illustrates the command interface, not a general-purpose tool-use agent.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from skillrevise.llm import CommandLLMClient


def load_values(workspace: Path) -> list[int]:
    payload = json.loads((workspace / "request.json").read_text(encoding="utf-8"))
    values = payload.get("values") if isinstance(payload, dict) else None
    if not isinstance(values, list) or not all(type(value) is int for value in values):
        raise ValueError("request.json must contain an integer values list.")
    return values


def execute(workspace: Path) -> None:
    instruction = os.environ["SKILL_REVISE_INSTRUCTION"]
    skill_path = os.environ.get("SKILL_REVISE_SKILL_PATH", "")
    skill = Path(skill_path).read_text(encoding="utf-8") if skill_path else "No skill supplied."
    prompt = "\n\n".join([
        "Complete the task using the supplied public input. Return only the requested JSON.",
        "Task instruction:\n" + instruction,
        "Optional reusable skill guidance:\n" + skill,
        "REQUEST_JSON:\n" + json.dumps({"values": load_values(workspace)}),
    ])
    command = os.environ.get("SKILL_REVISE_EXAMPLE_EXECUTOR_COMMAND") or shlex.join([
        sys.executable, "-m", "skillrevise.llm.command",
    ])
    timeout = int(os.environ.get("SKILL_REVISE_TIMEOUT", "600"))
    response = CommandLLMClient(command, timeout_seconds=timeout).complete(prompt, purpose="task_execution")
    (workspace / "result.json").write_text(response.text, encoding="utf-8")
    # 'success' here means process completion, not verifier success. The main
    # adapter invokes --verify independently and uses that verdict for utility.
    trace = {
        "status": "success",
        "steps": 1,
        "tool_calls": 0,
        "latency_seconds": response.latency_seconds,
        "outcome_summary": "Wrote the model response; independent validation is pending.",
        "events": [{
            "step_index": 1,
            "kind": "model_output",
            "summary": "Produced a candidate JSON artifact.",
            "evidence": response.text,
            "metadata": {},
        }],
        "metadata": {"example_executor": True, "token_usage_available": False},
    }
    Path(os.environ["SKILL_REVISE_TRACE_PATH"]).write_text(json.dumps(trace), encoding="utf-8")


def verify(workspace: Path) -> tuple[bool, str]:
    values = load_values(workspace)
    try:
        candidate = json.loads((workspace / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return False, "FAIL: output is missing or is not valid JSON."
    if not isinstance(candidate, dict) or set(candidate) != {"sorted_unique", "count", "sum"}:
        return False, "FAIL: output schema does not match the required fields."
    unique = candidate["sorted_unique"]
    if (
        not isinstance(unique, list)
        or not all(type(value) is int for value in unique)
        or type(candidate["count"]) is not int
        or type(candidate["sum"]) is not int
    ):
        return False, "FAIL: output fields have incorrect types."
    if unique != sorted(set(values)):
        return False, "FAIL: sorted_unique does not satisfy the sorting/deduplication contract."
    if candidate["count"] != len(values) or candidate["sum"] != sum(values):
        return False, "FAIL: aggregate fields do not satisfy the original-input contract."
    return True, "PASS: all public output constraints are satisfied."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Run the independent checker; never calls an LLM.")
    args = parser.parse_args(argv)
    workspace = Path(os.environ["SKILL_REVISE_WORKSPACE"])
    if args.verify:
        success, summary = verify(workspace)
        print(summary)
        return 0 if success else 1
    execute(workspace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
