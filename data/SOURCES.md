# Benchmark provenance and license boundary

The manifests in this directory freeze the task sets used in the SkillRevise
camera-ready evaluation. The task contents originate from the benchmark projects
listed below and remain subject to their upstream licenses and notices. The
repository-level MIT License covers SkillRevise's own code and documentation; it
does not relicense third-party task inputs, fixtures, repositories, or tests.

| Local bundle | Frozen local count | Upstream project | Local transformation |
| --- | ---: | --- | --- |
| `skillsbench/` | 86 | [SkillsBench](https://github.com/benchflow-ai/skillsbench) | Materialized in the SkillsBench-style task-directory interface; build-only ground-truth generators and answer lists are excluded. |
| `skilllearnbench/` | 50 | [SkillLearnBench](https://github.com/cxcscmu/SkillLearnBench) | Random evaluation slice exported into independent SkillsBench-style task directories. |
| `swe-skills-bench/` | 70 | [SWE-Skills-Bench](https://github.com/GeniusHTX/SWE-Skills-Bench) | Hard slice exported while retaining repository prompts, environments, and test-based evaluators. |

The authoritative membership of each local bundle is its
`skillsbench_tasks.json` manifest. The corresponding `all_jobs.json` is a compact
task-id list for launchers. Conversion and selection helpers live in `scripts/`.

## Reproducibility boundary

The current release records the final local task membership but does not recover
an upstream commit identifier for every materialized file. Consequently, the
bundles support inspection and execution of the released snapshot, while exact
reconstruction from a named upstream commit additionally requires the original
experiment provenance. The repository version and task manifests identify the
distributed snapshot. Normal runs load the selected tasks without scanning the
entire data directory.

Before redistributing a derived bundle, review the current license and data terms
of every upstream project and of any repositories or assets embedded in its
tasks.
