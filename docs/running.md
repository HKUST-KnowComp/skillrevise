# Running SkillRevise

This page gives the practical commands for using the public release. Run the
commands from the repository root unless noted otherwise.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev,benchmarks]"
```

The core package is mostly standard-library based. The `benchmarks` extra adds
PyYAML for the SWE-Skills-Bench export helper.

## Smoke Check

```bash
pytest
```

Run a baseline-only synthetic episode on one bundled task:

```bash
skillrevise data/skillsbench/skillsbench_tasks.json \
  --manifest-kind skillsbench \
  --workspace-root . \
  --mock \
  --baseline-only \
  --limit 1 \
  --output runs/baseline_smoke.json
```

The deterministic `--mock` adapter checks package plumbing only. It does not
execute the benchmark and must not be used for paper results. SkillRevise never
falls back to it silently: the CLI requires exactly one of `--mock` or
`--harness-command`.

## Real Executor Runs

Real runs require an external agent harness. The public adapter materializes the
workspace and skill, launches the command, validates its trace status, runs the
task verifier, and records artifacts. It does not bundle the paper's
provider-specific Codex or Claude Code launchers.

The harness receives the task through environment variables and writes a JSON
trace to `SKILL_REVISE_TRACE_PATH`. See
[reproducibility.md](reproducibility.md) for the command and verification
contract. A paper-protocol command template is:

```bash
skillrevise data/skillsbench/skillsbench_tasks.json \
  --manifest-kind skillsbench \
  --workspace-root . \
  --harness-command "path/to/paper-compatible-harness" \
  --executor-id "<executor-model-and-harness-version>" \
  --artifacts-root runs/artifacts \
  --limit 1 \
  --author-mode llm-principle-bank \
  --diagnosis-mode heuristic \
  --revision-mode llm-principle-bank \
  --llm-command "python -m skillrevise.llm.command" \
  --principle-retrieval hybrid-rrf \
  --principle-embedding-model "qwen/qwen3-embedding-4b" \
  --principle-embedding-url "<OpenAI-compatible embeddings endpoint>" \
  --max-revisions 3 \
  --max-heldout 0 \
  --stop-on-success \
  --continue-after-non-improving-revision \
  --strict-llm \
  --output runs/skillrevise.json \
  --summary-output runs/skillrevise_summary.json
```

The reported SkillsBench cost profile uses deterministic, execution-grounded
Diagnosis (`--diagnosis-mode heuristic`) and one logical LLM revision-generation
call per generated repair. The optional `--diagnosis-mode llm` path adds a
separate logical call and therefore defines a different controller-cost profile.
Provider retries and dense-embedding requests are accounted for separately from
logical revision calls.

For an authenticated embeddings endpoint, set
`SKILL_REVISE_PRINCIPLE_EMBEDDING_API_KEY`; this is distinct from
`SKILL_REVISE_REVISION_LLM_API_KEY`. Keep credentials in environment or local
configuration, not in command-line arguments. An embedding cache must be
complete and be read with the same `--principle-embedding-model` used to create
it; otherwise missing entries are requested from the configured backend.

The bundled task manifests record Harbor verifier entrypoints, which write the
verdict to `/logs/verifier/reward.txt` and intentionally exit zero. They are not
executed as host-side exit-code verifiers. A paper-compatible harness must run
the Harbor environment and emit a validated self-verification receipt, or the
caller must provide a separate `--verifier-command` whose exit code represents
the verdict. Without either source, evaluation fails closed.

For paired experiments, run no-skill and with-skill executions in one invocation,
or reuse a completed baseline with `--baseline-run` and a matching
`--executor-id`. Reuse checks selected task contents, executor identity, command
arguments, retry policy, timeout, and verifier settings. A baseline covering more
tasks can supply a selected subset. Module, `uv`, and Docker launchers work the
same way as direct scripts; keep their execution environment consistent when
reusing results.

## Camera-Ready Unstructured Control

The paper's Unstructured Repeated Revision result is a matched-maxrev3
test-time-scaling control, not the within-framework Free-form Revision ablation.
Run each task with the exact task-specific `S0` used by its matched SkillRevise
condition:

```bash
skillrevise data/skillsbench/skillsbench_tasks.json \
  --manifest-kind skillsbench \
  --workspace-root . \
  --task-id "<task-id>" \
  --initial-skill "<path/to/that-task-v0.md>" \
  --experiment-mode unstructured-repeated-revision \
  --harness-command "path/to/paper-compatible-harness" \
  --executor-id "<executor-model-and-harness-version>" \
  --llm-command "python -m skillrevise.llm.command" \
  --max-revisions 3 \
  --output runs/unstructured_control.json
```

This mode sends verifier-visible summaries and evidence directly to its dedicated
unstructured prompt, executes all three revisions even after an earlier pass,
disables transfer and the other SkillRevise components, and reports terminal
`v3` rather than a utility-selected rollback. In contrast, `--revision-mode
llm-freeform` stays inside the SkillRevise lifecycle and corresponds to the
paper's Free-form Revision operator ablation. Paper-matched component ablations
require one `--task-id` and that task's `--initial-skill` so every condition
shares the same task-specific `S0`; run the 86 tasks separately and aggregate
their saved receipts.

The external harness is responsible for making those fields answer-safe:
they may report public verifier-visible failures, but must not include hidden
expected outputs, solution text, or oracle-only paths.

## LLM Configuration

`skillrevise` talks to LLMs through an external command. The bundled
`skillrevise-llm` command reads a prompt from stdin and writes the completion to
stdout.

Set provider credentials through environment variables. Example with a generic
OpenAI-compatible endpoint:

```bash
export SKILL_REVISE_REVISION_LLM_PROVIDER=openai
export SKILL_REVISE_REVISION_LLM_MODEL="<model-name>"
export SKILL_REVISE_REVISION_LLM_API_KEY="<api-key>"
```

For a custom `--llm-command`, the default outer command timeout is 600 seconds.
When the bundled provider wrapper is selected, the CLI instead derives this
outer timeout from the configured per-request HTTP timeout, retry count, and
backoff so the wrapper is not terminated before its own retries can finish. An
explicit shorter `--llm-timeout` is rejected; reduce the backend retry settings
as well if a smaller end-to-end deadline is required.

For a synthetic LLM-path smoke check, use the explicit mock adapter and BM25
retrieval so no embedding service is required:

```bash
skillrevise data/skillsbench/skillsbench_tasks.json \
  --manifest-kind skillsbench \
  --workspace-root . \
  --mock \
  --limit 1 \
  --author-mode llm-principle-bank \
  --diagnosis-mode llm \
  --revision-mode llm-principle-bank \
  --llm-command "python -m skillrevise.llm.command" \
  --principle-retrieval bm25 \
  --output runs/llm_smoke.json \
  --max-revisions 1
```

This remains a development check, not a benchmark run. The paper's hybrid-RRF
configuration combines BM25 with dense retrieval and requires either
`--principle-embedding-url` (or its environment equivalent) or a complete
`--principle-embedding-cache`.

If you have an external repair-principle bank, add:

```bash
--principle-bank path/to/principle_bank.json
```

The file can be a list of principle objects or an object containing
`"principles": [...]`. `PrincipleBank.write_json` also includes an optional
`schema_version`. Legacy banks without that field or provenance metadata are
accepted; duplicate IDs and malformed repair fields raise clear errors.

If no external bank is provided, SkillRevise uses its built-in seed principles.

## Selection And Stopping

The paper labels `v1` and `v3` are revision-budget conditions: the final result
is the highest-utility candidate observed with at most one or three revisions.
The search state and returned artifact are separate. Each evaluated candidate
becomes the base for a possible next revision, even when it does not improve the
incumbent; final selection still returns the best observed skill. Reported runs
use terminal-on-success stopping, so candidate generation ends after the first
verifier pass.

The corresponding defaults are `--max-revisions 3`, `--stop-on-success`, and
`--continue-after-non-improving-revision`. The negative form of the latter is
rejected because it would collapse the camera-ready search/selection separation.

## Principle-Memory Calibration

For complete runnable commands, task manifests, and a small executor/checker,
see [Absorb principles, freeze the bank, and evaluate](../examples/absorb_and_evaluate/README.md).
This example uses fresh toy inputs, not the paper's experiment artifacts.

Evaluation banks are read-only by default. To build or extend a bank on a
separate calibration split, use an LLM-backed run and explicitly add:

```bash
--enable-principle-absorption \
--principle-absorption-mode llm \
--principle-bank-output path/to/calibrated_bank.json
```

Paper-aligned absorption requires the configured `--llm-command`; a legacy
heuristic compatibility path is only a development aid and is not evidence for
the paper's LLM-based absorption protocol.

Freeze that output before held-out evaluation: pass it with `--principle-bank`
and omit `--enable-principle-absorption`. Never absorb evaluation-task feedback
into a bank used by later evaluation tasks.

The two-stage procedure does not require the paper's banks or original splits.
Start with the example's empty bank, the built-in generic principles, or your own
bank. Use your calibration tasks to update it, then load the saved output for
evaluation without the absorption flag. An unchanged or empty bank is a valid
outcome if no repair qualifies for admission. `skillrevise-check-split` is an
optional read-only membership preflight; see [reproducibility.md](reproducibility.md)
for its limits. Domain-specific tasks still require an appropriate environment
adapter and verifier; the toy executor is not an ALFWorld or BFCL adapter.

## Bundled Benchmark Commands

```bash
skillrevise data/skillsbench/skillsbench_tasks.json \
  --manifest-kind skillsbench \
  --workspace-root . \
  --harness-command "path/to/paper-compatible-harness" \
  --executor-id "<executor-model-and-harness-version>"

skillrevise data/skilllearnbench/skillsbench_tasks.json \
  --manifest-kind skillsbench \
  --workspace-root . \
  --harness-command "path/to/paper-compatible-harness" \
  --executor-id "<executor-model-and-harness-version>" \
  --max-heldout 0

skillrevise data/swe-skills-bench/skillsbench_tasks.json \
  --manifest-kind skillsbench \
  --workspace-root . \
  --harness-command "path/to/paper-compatible-harness" \
  --executor-id "<executor-model-and-harness-version>"
```

Use `--limit N` for quick checks and `--output` plus `--summary-output` for
artifact paths. These commands load the public task bundles but reproduce the
paper only when the external harness matches its executor/provider protocol and
the explicit authoring, Diagnosis, revision, retrieval, and selection settings
from the paper-protocol command above are also supplied. Bare template/heuristic
defaults are development or custom runs, not paper evidence.

## Export And Selection Helpers

Helper scripts can recreate task bundles from source benchmark checkouts,
materialize explicit task-selection files, and inspect candidate skill
artifacts:

```bash
python scripts/export_swe_skills_bench_as_skillsbench.py path/to/SWE-Skills-Bench \
  --output-root data/swe-skills-bench \
  --manifest-root data/swe-skills-bench

python scripts/export_skilllearnbench_as_skillsbench.py path/to/SkillLearnBench \
  --output-root data/skilllearnbench \
  --manifest-root data/skilllearnbench

python scripts/select_swe_tasks.py --help
python scripts/select_skilllearnbench_tasks.py --help
python scripts/audit_publishable_skills.py path/to/candidate_skills
```

Use the selection scripts when you want to regenerate manifests from an explicit
task-selection file.
