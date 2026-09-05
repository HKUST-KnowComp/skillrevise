# Benchmark Data

This directory contains the final benchmark bundles used by the SkillRevise
main experiments. Each bundle is already materialized into a SkillsBench-style
layout and can be loaded directly by the `skillrevise` CLI.

Bundles:

- `skillsbench/`: final 86-task SkillsBench subset.
- `swe-skills-bench/`: final 70-task SWE-Skills-Bench subset exported into SkillsBench-style task directories.
- `skilllearnbench/`: final 50-task SkillLearnBench subset exported into SkillsBench-style task directories.

Each bundle contains:

- `tasks/`: task directories with `instruction.md`, `task.toml`, `environment/`, and `tests/`.
- `skillsbench_tasks.json`: task manifest for `--manifest-kind skillsbench`.
- `all_jobs.json`: compact task id list for batch launchers.

See [`SOURCES.md`](SOURCES.md) for upstream provenance and the license boundary.
From the repository root, smoke-test bundle loading with:

```bash
skillrevise data/skillsbench/skillsbench_tasks.json \
  --manifest-kind skillsbench --workspace-root . \
  --mock --baseline-only --limit 1 \
  --output runs/bundle_load_smoke.json
```

This uses the synthetic adapter and is not a benchmark result. Real evaluation
requires a Harbor-compatible external harness that returns a validated reward
receipt; the bundled `tests/test.sh` scripts encode pass/fail in
`/logs/verifier/reward.txt` and intentionally exit zero for Harbor collection.
