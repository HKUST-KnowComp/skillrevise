# Bundled Benchmarks

The `data/` directory contains the task inputs and manifests for the three main SkillRevise benchmark suites. Each bundle is converted to a SkillsBench-style layout and can be loaded with `--manifest-kind skillsbench`. Loading a bundle does not by itself reproduce the paper's provider-specific executor harness.

## Bundles

| Bundle | Tasks | Manifest |
| --- | ---: | --- |
| `data/skillsbench/` | 86 | `data/skillsbench/skillsbench_tasks.json` |
| `data/skilllearnbench/` | 50 | `data/skilllearnbench/skillsbench_tasks.json` |
| `data/swe-skills-bench/` | 70 | `data/swe-skills-bench/skillsbench_tasks.json` |

## Paper Protocol

The paper evaluates a unified verifier-driven protocol across these three benchmark sources:

- **SkillsBench**: professional agent tasks in the original SkillsBench-style interface.
- **SkillLearnBench-Random**: a 50-task SkillLearnBench subset exported into independent SkillsBench-style task directories.
- **SWE-Skills-Bench-Hard**: a 70-task software-engineering subset exported into the same task interface while preserving repository prompts, environments, and test-based evaluators.

The main setting uses a revision budget of three rounds. Skill authoring and revision use GPT-5.5 unless otherwise stated, and executor models vary across the reported runs. All matched conditions use the same task interface, executor, workspace, and verifier. The paper uses terminal-on-success stopping and a fixed Principle Memory during evaluation.

## Main GPT-5.5 Results

| Benchmark | No skill | Skill-Creator | Skill v0 | SkillRevise v3 |
| --- | ---: | ---: | ---: | ---: |
| SkillsBench | 31/86 | 34/86 | 35/86 | **53/86** |
| SkillLearnBench-Random | 20/50 | 17/50 | 23/50 | **29/50** |
| SWE-Skills-Bench-Hard | 28/70 | 27/70 | 29/70 | **33/70** |

`Skill v0` is the initial skill inside the revision run before any revision. `SkillRevise v3` is the utility-selected best-observed skill within a maximum of three revisions after re-execution; it is not necessarily the terminal generated version. Search follows the latest evaluated candidate, while the returned artifact remains the best observed by utility.

The paper also studies cross-model transfer on the 57-task GPT-5.5 source-success subset:

![Cross-model transfer](assets/cross_model_transfer.jpg)

## Domain-Specific Calibration Studies

The camera-ready paper also reports two calibration-then-freeze studies with Qwen3-8B:

| Domain | Calibration and frozen bank | Held-out evaluation |
| --- | --- | ---: |
| ALFWorld | 25 calibration tasks produce 10 principles | 100 tasks |
| BFCL-v4 single-turn | Separate frozen bank of 6 principles | 100 tasks |
| BFCL-v4 multi-turn base | Separate frozen bank of 5 principles | 100 tasks |

Under the camera-ready protocol, no evaluation-task feedback is written back to
these banks. BFCL-v4 single-turn uses the official AST checker; multi-turn base
uses `bfcl-eval` version 2026.3.23. The public package includes an ALFWorld task
loader and a generic external-command adapter, but not the paper's
provider-specific ALFWorld or BFCL launchers. Reproducing these studies therefore
requires an external Qwen3-8B execution harness and the corresponding evaluator
integration.

These rows describe the paper studies. The public example instead lets users
build a new bank from their own calibration tasks and evaluate it on separate
tasks; it does not distribute the paper-run domain banks, splits, or results.
See the [complete example](../examples/absorb_and_evaluate/README.md) and
[reproducibility.md](reproducibility.md) for the interface and split-check command.

## Common Layout

Each bundle contains:

- `README.md`: bundle-specific notes.
- `skillsbench_tasks.json`: manifest consumed by the SkillRevise loader.
- `all_jobs.json`: compact task-id list for batch launchers.
- `tasks/`: materialized task directories.

Each task directory is expected to contain:

- `instruction.md`: task instruction shown to the agent.
- `task.toml`: SkillsBench-style task metadata.
- `environment/`: task files, repositories, fixtures, or other inputs.
- `tests/test.sh`: Harbor verifier entrypoint. It writes the verdict to
  `/logs/verifier/reward.txt`; its exit code is only collection status.

The manifest is a JSON object with `benchmark`, `count`, and `tasks` fields. Each task item contains a `task_id`, `family`, instruction text, acceptance criteria, tags or context when available, and metadata. For bundled tasks, `metadata.repo_path` is relative to the repository root so it works when commands are run with `--workspace-root .`.

## Loading Bundles

From the repository root:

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

The command must emit a valid harness trace and a validated receipt from the
Harbor reward-file verifier, unless a separate authoritative
`--verifier-command` is supplied. A configured independent verifier takes
precedence over a harness receipt. See [reproducibility.md](reproducibility.md)
for the interface and fail-closed behavior.

These are bundle-loading examples only. Their bare template/heuristic generation
defaults are intended for development or custom runs and are not paper evidence;
use the fully specified paper-protocol command in [running.md](running.md) for a
camera-ready-aligned run.
