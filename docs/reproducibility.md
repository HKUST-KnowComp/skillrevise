# Reproducibility Contract

This release separates the SkillRevise method from the model-provider harness
used to execute a task. The package supplies task loaders, the revision loop,
verification, utility selection, and artifact reporting. A real run must supply
an executor with `--harness-command`. A small text-only executor with a separate
checker is supplied in the [absorb-and-evaluate example](../examples/absorb_and_evaluate/README.md);
the paper's Codex, Claude Code, ALFWorld, and BFCL provider launchers are not bundled.

## Execution Adapter Boundary

The CLI requires exactly one execution mode:

- `--mock` selects a deterministic synthetic adapter for development checks. It
  never constitutes benchmark evidence.
- `--harness-command "..."` launches a real external agent harness.

`--executor-id` records a model/harness label. It is optional for a fresh run
and required when reusing a saved no-skill baseline.

There is no implicit mock fallback. The command harness receives:

| Environment variable | Meaning |
| --- | --- |
| `SKILL_REVISE_TASK_ID` | Current task identifier |
| `SKILL_REVISE_INSTRUCTION` | Task instruction |
| `SKILL_REVISE_WORKSPACE` | Materialized task workspace |
| `SKILL_REVISE_SKILL_PATH` | Installed skill path, or an empty string for no-skill execution |
| `SKILL_REVISE_TRACE_PATH` | Path where the harness may write its JSON trace |
| `SKILL_REVISE_TIMEOUT` | Task execution timeout |

The harness must exit nonzero on execution failure. If it writes a trace, the
top-level JSON object may contain:

```json
{
  "status": "success",
  "success": true,
  "tokens": 1234,
  "tool_calls": 12,
  "steps": 18,
  "latency_seconds": 42.1,
  "outcome_summary": "Agent execution completed.",
  "events": [
    {
      "step_index": 1,
      "kind": "tool",
      "summary": "Inspected the workspace",
      "evidence": "...",
      "metadata": {}
    }
  ],
  "metadata": {}
}
```

Nonzero process status, timeouts, malformed trace fields, explicit failure, or
unsupported status values fail or abort evaluation and cannot be counted as
passes. The adapter measures wall-clock latency around the external process;
any `latency_seconds` reported by the harness is retained separately as
`provider_reported_latency_seconds` and cannot change selector utility. On
timeout, POSIX launchers terminate the command's complete process group before
the run returns, with a bounded TERM-to-KILL fallback.

When a task pins `metadata.commit`, the adapter resolves it in the source
repository and materializes an independent local clone before detached checkout.
It never copies a linked-worktree `.git` pointer and then operates on it. For an
unpinned copied workspace, Git control files are excluded from the copy so an
external harness cannot mutate the source checkout through shared metadata.

## Verification Boundary

Execution completion is not task success. After the harness returns, the public
adapter requires one of:

1. an independent verifier supplied with `--verifier-command` or by a task
   using the explicit `command-exit-code` protocol; or
2. a harness self-verification receipt with this exact schema:

```json
{
  "self_verification": {
    "schema_version": "skillrevise.self-verification.v1",
    "validated": true,
    "task_id": "the-current-task-id",
    "success": true,
    "exit_code": 0,
    "summary": "All required checks passed.",
    "verifier": "name-and-version-of-the-checker",
    "reward": 1.0
  }
}
```

The receipt belongs at the trace top level. Its task ID, types, reward range,
and agreement between `success` and `exit_code` are validated. Harness metadata
outside this receipt cannot set utility reward. If an independent verifier is
configured, it is always authoritative even when the harness also supplies a
receipt. If neither verification source exists, the run fails closed.
`--disable-verifier` is safe only when the harness emits a valid receipt;
otherwise it also produces a failed evaluation.

Both `--harness-command` and `--verifier-command` execute caller-supplied local
programs. The package does not sandbox those programs; run untrusted benchmark
code inside an external container or sandbox. The verifier launcher limits its
inherited environment to common runtime variables, but environment scrubbing is
not filesystem isolation. Likewise, a self-verification receipt is
schema-validated evidence asserted by the configured harness, not a
cryptographically authenticated independent verdict. Prefer an isolated
independent verifier whenever the harness or agent cannot be trusted. For
bundled Harbor tasks, verifier-source files are hashed before and after agent
execution; modifications fail closed, while generated Python cache files are
ignored.

The bundled Harbor directory is a trusted task bundle, not an agent-visible
working directory. It contains environment build inputs and verifier assets,
and a source benchmark may also contain build-only ground-truth or oracle
material. The external wrapper must build the declared task environment and
mount only its intended runtime files into the agent session; it must never
expose bundle-only `tests/`, `groundtruth/`, solution, or other oracle assets to
the agent. The generic command adapter cannot enforce that container boundary.

The bundled manifests use `verifier_protocol: harbor-reward-file`. Their
`tests/test.sh` entrypoints run inside Harbor, write the actual verdict to
`/logs/verifier/reward.txt`, and intentionally exit zero so Harbor can collect
the result. The generic adapter therefore never interprets those script exit
codes as task success. The external Harbor wrapper must convert the collected
reward into the validated receipt above.

## Camera-Ready Protocol

For the reported main runs:

- `maxrev1` and `maxrev3` allow at most one and three revisions;
- each generated candidate is re-executed before it can be selected;
- Diagnosis emits an explicit Boolean revision verdict, and the gate abstains
  unless a claimed skill-level defect is supported by concrete execution or
  verifier evidence; LLM-produced evidence snippets must also occur verbatim in
  the current with-skill trajectory, verifier result, benchmark outcome, or an
  explicit paired-run comparison that names both conditions;
- the next search step uses the latest evaluated candidate, while the returned
  artifact is the highest-utility version in the evaluated history;
- candidate generation stops after the first verifier success;
- main-run candidate selection uses only the current task (`--max-heldout 0`);
  cross-task transfer is a separate, explicit analysis;
- Principle Memory is fixed before evaluation, and evaluation traces are not
  absorbed back into the bank; and
- hybrid-RRF retrieval combines BM25 and dense retrieval and therefore requires
  a configured embedding endpoint or a complete embedding cache.

The corresponding public CLI defaults are a three-revision budget,
terminal-on-success stopping, continuation from non-improving evaluated
candidates, and strict LLM error handling. The reported SkillsBench cost profile
uses deterministic, execution-grounded Diagnosis (`--diagnosis-mode heuristic`),
so each generated repair requires one logical LLM revision call and Diagnosis
adds no separate LLM call. The optional `--diagnosis-mode llm` path adds one
logical LLM call per diagnosed round and therefore has a different controller-cost
profile. Provider retries and dense-embedding requests are distinct from these
logical controller calls. Disabling strict LLM handling permits revision fallback
and allows malformed principle-abstraction calls to be skipped, and therefore
also defines a different protocol.

The camera-ready appendix lists the five descriptive Diagnosis fields. The
public release makes the gate verdict explicit with an additional required
Boolean `revision_warranted` field. This is a fail-closed schema hardening of the
stated Diagnosis Gate. It applies to deterministic Diagnosis as well as the
optional LLM path; legacy five-key LLM outputs must be regenerated before use.

The public `full` utility preset uses implementation defaults
`alpha=1.0`, `beta=0.35`, `gamma=0.35`, and `lambda=0.75`; every run receipt
records the effective values, including CLI overrides. The camera-ready paper
defines the utility terms but does not report numerical coefficients, so exact
reproduction of an archived paper run requires its retained run configuration
rather than assuming these public defaults. With the main protocol's
current-task-only selection, both transfer gain and cross-task interference are
inactive; a current-task regression is already represented once by the outcome
term.

Embedding cache vectors and HTTP responses are checked for finite numeric
values, expected counts, and consistent dimensions. Each revision trace records
retrieved principle IDs, ranks, and scores.
Authenticated HTTP endpoints use the dedicated
`SKILL_REVISE_PRINCIPLE_EMBEDDING_API_KEY`, not the revision-model credential.
The cache key binds the embedding model and input text, so a cache must be
complete and used with the same model that generated it.

Principle absorption is opt-in. For the paper-aligned protocol, configure the
LLM command and use `--enable-principle-absorption` with
`--principle-absorption-mode llm` only on a separate calibration or
post-evaluation split, save the result with `--principle-bank-output`, and then
evaluate that bank without the absorption flag. The bank is saved atomically
after every completed task. The legacy heuristic compatibility path is a
development option.

In the public implementation, a candidate's transferability is operationalized
by the LLM abstraction guard plus filters against task identifiers, answers,
constants, paths, and verifier shortcuts. It is not an independently measured
held-out admission test. Any claim of empirical transfer therefore requires a
separate frozen-bank evaluation such as the domain studies in the paper.

The release supports building and evaluating **your own** banks. The complete
[example](../examples/absorb_and_evaluate/README.md) starts from an empty bank,
runs calibration episodes, saves accepted principles, and evaluates separate
tasks with that bank read-only. Paper-run domain banks, membership lists, and
results are outside this example's scope; it is not an exact rerun of the reported
domain rows. For other environments, supply their executor and verifier adapters.
A bank being read-only during evaluation does not establish that its construction
excluded evaluation experience; use separate calibration/evaluation inputs.

Before a new frozen-bank evaluation, check the complete calibration membership
(including unsuccessful attempts) against the evaluation manifest:

```bash
skillrevise-check-split \
  --calibration path/to/calibration_tasks.json \
  --evaluation path/to/evaluation_tasks.json \
  --bank path/to/calibrated_bank.json
```

This read-only command accepts a list of task IDs/objects, a `tasks` manifest,
or an archived `results` list. It compares task IDs and available
benchmark-qualified `metadata.raw_case_id` aliases; it also checks explicit
`supporting_episodes[].task_id` and `provenance.created_from_episode` bank
references. Exit status is 1 for detected overlap and 2 for invalid input.
Status `disjoint_ids_only` is deliberately not a certification: renamed cases
without source IDs, incomplete manifests, opaque episode references, freeze
timing, and semantic overlap still require separate verification. This is an
explicit preflight command, not an automatic gate on every CLI run.

Principle-bank JSON can be a list or an object containing `principles`.
`write_json` includes `schema_version: skillrevise.principle-bank.v1`, but
legacy banks without schema or provenance metadata are also accepted.
For historical banks that omit `trigger_evidence`, `trigger` is accepted as its
alias without rewriting the source file. An explicitly invalid
`trigger_evidence` is still rejected. Format compatibility does not establish
that a bank is appropriate for a particular evaluation split.
Required repair fields, unique IDs, status/version values, and finite utility
statistics are validated when loading.

## What The Bundles Reproduce

The three bundled SkillsBench-style datasets reproduce the public task inputs,
directory structure, manifest metadata, and Harbor verifier entrypoints. They do not
fix a model API version or reproduce a provider-specific executor merely by
being loaded. A claim of exact paper-protocol reproduction additionally needs:

- the intended executor/model and authoring/revision model;
- a compatible external harness command;
- the fixed Principle Memory and retrieval configuration;
- the original task selection and timeout settings; and
- retained run artifacts with valid verifier evidence.

The top-level run JSON records task IDs, input paths, model/retrieval settings,
revision budget, utility weights, and results. It is saved atomically after every
completed task, so an
interrupted batch retains its completed prefix with `completed: false` and
explicit completion counts. Compact summaries include the same experiment
configuration and the full result path. Commands redact credentials; stored
paths omit host directory prefixes. Detailed artifacts retain task text,
skills, diagnoses, and raw execution feedback, so review those before sharing.

`--baseline-run` reuses completed no-skill evaluations for selected tasks.
It checks task contents, executor identity, command arguments, retry policy,
timeout, and verifier settings. It does not scan or hash code, data bundles,
interpreters, or caches. Changes to unrelated tasks or revision code do not
invalidate the baseline. The caller is responsible for keeping the underlying
executor environment consistent with its label.

For a dependency-free plumbing check, use the explicit `--mock` adapter and
`--principle-retrieval bm25`; do not compare its outputs with paper numbers.
