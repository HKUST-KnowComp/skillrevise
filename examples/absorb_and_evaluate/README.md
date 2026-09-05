# Absorb principles, freeze the bank, and evaluate

This is a minimal example for running your own experiments. It contains newly
written toy tasks, an empty bank, and a small text-only LLM executor with a
separate deterministic verifier. It does **not** contain paper-run banks,
calibration splits, or reported results. It is not an ALFWorld/BFCL adapter.

## Setup

Run from the repository root after installing `python -m pip install -e .`.
Configure your model backend as described in
[LLM configuration](../../docs/running.md#llm-configuration), or substitute your
own command that reads a prompt from stdin and writes the response to stdout.
Keep credentials out of scripts and command-line arguments.

The commands below make real model calls when you run them. Set the executor
command separately if you want a different executor and revision model.
The same backend is used for both in this short example.

```bash
EXAMPLE="$PWD/examples/absorb_and_evaluate"
PYTHON="$(command -v python)"
LLM_COMMAND="\"$PYTHON\" -m skillrevise.llm.command"
export SKILL_REVISE_EXAMPLE_EXECUTOR_COMMAND="$LLM_COMMAND"

# Use a new output directory for each independent experiment.
OUT="$PWD/runs/absorb-and-evaluate"

python -m skillrevise.benchmarks.calibration \
  --calibration "$EXAMPLE/calibration_tasks.json" \
  --evaluation "$EXAMPLE/evaluation_tasks.json"
```

The example executor only asks the model for an output artifact; it does not
execute model-generated code. The verifier independently checks the output and
returns constraint-level feedback without printing expected answers. This is
an interface example, not a sandbox for arbitrary tool-using agents.

## 1. Calibration: run repair episodes and save accepted principles

```bash
python -m skillrevise.cli "$EXAMPLE/calibration_tasks.json" \
  --manifest-kind generic \
  --harness-command "\"$PYTHON\" \"$EXAMPLE/harness.py\"" \
  --verifier-command "\"$PYTHON\" \"$EXAMPLE/harness.py\" --verify" \
  --llm-command "$LLM_COMMAND" \
  --author-mode llm \
  --diagnosis-mode heuristic \
  --revision-mode llm-principle-bank \
  --principle-bank "$EXAMPLE/empty_bank.json" \
  --principle-retrieval bm25 \
  --enable-principle-absorption \
  --principle-absorption-mode llm \
  --principle-bank-output "$OUT/bank.json" \
  --utility-preset success-only \
  --max-revisions 3 --max-heldout 0 --strict-llm \
  --artifacts-root "$OUT/calibration-artifacts" \
  --output "$OUT/calibration.json" \
  --summary-output "$OUT/calibration-summary.json"
```

Absorption runs after a complete episode. A principle is added only if the
selected repair passes the admission checks (including improved outcome,
positive utility and grounded evidence) and its LLM abstraction passes the
content filters. If no episode qualifies, `bank.json` can legitimately remain
empty. Do not force a principle into the bank to obtain a non-empty result.
The bank is checkpointed after each completed task; use only a completed
calibration run for the frozen evaluation. `calibration.json` records
`completed`, `num_completed`, `num_expected`, and `absorbed_principles`.

To extend an existing bank, replace `empty_bank.json` with your input bank and
write to a different output path. To start with the seven built-in generic
principles, omit `--principle-bank`.

## 2. Evaluation: load the saved bank without absorption

```bash
python -m skillrevise.cli "$EXAMPLE/evaluation_tasks.json" \
  --manifest-kind generic \
  --harness-command "\"$PYTHON\" \"$EXAMPLE/harness.py\"" \
  --verifier-command "\"$PYTHON\" \"$EXAMPLE/harness.py\" --verify" \
  --llm-command "$LLM_COMMAND" \
  --author-mode llm \
  --diagnosis-mode heuristic \
  --revision-mode llm-principle-bank \
  --principle-bank "$OUT/bank.json" \
  --principle-retrieval bm25 \
  --utility-preset success-only \
  --max-revisions 3 --max-heldout 0 --strict-llm \
  --artifacts-root "$OUT/evaluation-artifacts" \
  --output "$OUT/evaluation.json" \
  --summary-output "$OUT/evaluation-summary.json"
```

There is no `--enable-principle-absorption` or `--principle-bank-output` in the
evaluation command. The input bank stays unchanged. Each task gets a new initial
skill; revisions retrieve the frozen principles, re-execute candidates, and
return the highest-utility observed skill. `--author-mode llm` does not inject
the bank into initial authoring; `llm-principle-bank` is a separate option if you
want principles at that stage too. No-skill, initial-skill, and selected-skill
outcomes are saved automatically. `--max-heldout 0` concerns sibling-task
selection inside an episode; it does not create your calibration/evaluation split.

For this tiny example BM25 avoids an embedding dependency, and success-only
utility avoids treating unavailable executor token usage as an efficiency
measurement. These are example settings, not paper-exact hyperparameters.
The text-only executor does not report API token usage; do not interpret the
generic adapter's zero default as a measured zero-token cost.

## Use your own tasks and executor

Replace the two manifests with your separate task sets. Generic records need
`task_id`, `family`, `instruction`, and `acceptance_criteria`; optional
`metadata.repo_path` identifies public runtime input files copied per execution.
Replace `harness.py` and `--verifier-command` with your executor/checker, following
the [command contract](../../docs/reproducibility.md#execution-adapter-boundary).
Keep hidden test/answer assets outside the agent-visible workspace. ALFWorld,
BFCL, or tool-use experiments require their corresponding environment adapters.

For additional settings, the existing CLI exposes `--max-revisions`,
`--repeat`, utility weights, retrieval methods, and component ablations. No
separate experiment orchestration framework is required.

## Offline verification

```bash
python -m pytest -q tests/test_absorb_and_evaluate_example.py
```

Tests run the real CLI, subprocess executor, verifier, bank persistence, and
reload path with a clearly labelled scripted test backend. They force a failed
initial attempt and a passing repair to cover the absorption branch, then
check retrieval during evaluation and byte-for-byte bank immutability. These
are software tests, not model-performance experiments; their outcomes are not
benchmark results.
