# SkillRevise Overview

SkillRevise is an execution-grounded framework for improving cold-start LLM-authored agent skills. A skill is treated as a procedural artifact that must be tested against the same environment and verifier where it will be used. The framework revises an initial skill from execution evidence, then keeps the best observed version under measured utility.

## Problem Setting

Agent skills describe reusable workflows, constraints, validation steps, and recovery strategies. In cold-start settings, the available skill is often written by an expert or generated once by an LLM. Such skills may look well formed while still being behaviorally weak: they may miss local setup steps, over-assume file paths, skip validation, or fail to preserve already-correct behavior.

SkillRevise addresses this gap by revising the skill artifact itself, rather than only retrying a single answer or accumulating a large history of prior trajectories.

## Method Components

SkillRevise uses three main components.

**Diagnosis** converts execution evidence into repair constraints. It records verifier-facing requirements, failure attribution, preservation constraints, and an explicit `revision_warranted` verdict. The Diagnosis Gate abstains unless that verdict is true and is backed by a typed failure label, nonempty causal judgment, and concrete execution/verifier evidence. In LLM mode, evidence must come from the current with-skill execution or an explicit paired comparison, and claimed snippets are checked against the supplied record before they can open the gate.

**Principle Memory** stores reusable repair principles. A principle describes when a repair pattern applies, what defect it addresses, what behavior the skill should induce, how to verify the repair, and when the pattern should not transfer. Evaluation uses a read-only bank fixed before the split begins. Optional absorption is a separate calibration or post-evaluation operation, not an online update from evaluation tasks.

**Revision Operator** edits the current skill using the diagnosis and selected principles. Revisions are execution-anchored: each meaningful text edit should induce a concrete action, inspection, validation, or fallback in the next run.

## Revision Loop

The bounded revision episode follows this flow:

1. Load a task manifest and materialize each task into a `TaskSpec`.
2. Create or load an initial skill.
3. Execute the task with the current skill.
4. Diagnose verifier-facing failures from the trajectory and result evidence.
5. Retrieve and bind relevant repair principles.
6. Generate an anchored candidate revision.
7. Re-execute the candidate on the same task.
8. Use the evaluated candidate as the next search state, while retaining the highest-utility observed skill for final return.

The standard paper setting uses a revision budget of three rounds, current-task-only selection (`--max-heldout 0`), and terminal-on-success stopping: candidate generation ends after the first verifier pass. The labels `v1` and `v3` therefore denote utility-selected best-observed outcomes with budgets of one and three revisions. They do not imply that the selected artifact is the latest generated version. Before success, the search path follows each newly evaluated candidate even if it does not improve the retained incumbent; the utility gate provides rollback only for the artifact ultimately returned. Cross-task transfer is evaluated separately rather than used to select the main-run artifact.

## Principle-Memory Protocols

The three main benchmark suites use a fixed seven-principle seed bank and disable evaluation-time absorption. The two domain-specific studies use calibration-then-freeze protocols with Qwen3-8B as executor:

- **ALFWorld:** 25 calibration tasks produce a 10-principle bank, which is frozen before evaluation on 100 held-out valid-seen and valid-unseen tasks.
- **BFCL-v4:** separate single-turn and multi-turn-base calibration stages produce 6- and 5-principle banks, respectively; each bank is frozen for its own 100-task evaluation.

The public package implements the generic lifecycle, Principle Memory, the ALFWorld task loader, and an external-command execution interface. The [absorb-and-evaluate example](../examples/absorb_and_evaluate/README.md) provides complete commands and a small executor/checker for building a bank from your own calibration tasks and using it read-only during evaluation. Paper-run domain banks and splits are not required. Other environments still need their corresponding adapters; the example is not a provider-specific Codex/Claude Code launcher or a turnkey ALFWorld/BFCL runner.

## Package Layout

- `skillrevise/core/`: task/result models, agents, execution loop, metrics, artifact I/O, and run reporting.
- `skillrevise/method/`: skill authoring, diagnosis, revision, principle retrieval, and skill parsing.
- `skillrevise/benchmarks/`: SkillsBench-style loaders, SkillLearnBench and SWE export support, ALFWorld loading, verifier helpers, and task selection.
- `skillrevise/llm/`: command-based LLM client and provider wrappers for OpenAI-compatible, OpenRouter, Anthropic, and Ollama-style endpoints.
- `scripts/`: release helpers for exporting benchmark data, selecting tasks, and auditing candidate skill bundles.
- `data/`: public task inputs and manifests in SkillsBench-style layout.

## Paper Link

Paper: [SkillRevise: Improving LLM-Authored Agent Skills via Trace-Conditioned Skill Revision](https://arxiv.org/abs/2606.01139)
