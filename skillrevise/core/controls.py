from __future__ import annotations

from collections.abc import Sequence

from skillrevise.core.metrics import trace_outcome_score
from skillrevise.core.models import (
    DiagnosisEvidence,
    DiagnosisReport,
    HarnessIteration,
    HarnessResult,
    PairedEvaluation,
    RepairPrinciple,
    TaskSpec,
)
from skillrevise.core.runner import PairedRunner
from skillrevise.method.authoring import SkillAuthor
from skillrevise.method.revision import RevisionEngine


class UnstructuredRepeatedRevisionLoop:
    """Matched-budget test-time-scaling control from the camera-ready paper.

    This control deliberately omits SkillRevise's Diagnosis, Principle Memory,
    structured revision contract, and utility rollback.  It passes the same
    verifier-visible summary and evidence fields directly to the dedicated
    unstructured rewriter, executes every requested round, and returns the
    terminal candidate. The external harness remains responsible for excluding
    hidden answers and oracle-only content from those fields.
    """

    def __init__(
        self,
        *,
        author: SkillAuthor,
        runner: PairedRunner,
        reviser: RevisionEngine,
        max_revisions: int = 3,
    ) -> None:
        if max_revisions < 0:
            raise ValueError("max_revisions must be non-negative")
        self.author = author
        self.runner = runner
        self.reviser = reviser
        self.max_revisions = max_revisions
        self.absorbed_principles: list[RepairPrinciple] = []

    def run_task(
        self,
        task: TaskSpec,
        *,
        heldout_tasks: Sequence[TaskSpec] | None = None,
    ) -> HarnessResult:
        if heldout_tasks:
            raise ValueError("The unstructured repeated-revision control does not use transfer selection.")

        initial_skill = self.author.author(task)
        current_skill = initial_skill
        current_evaluation = self.runner.evaluate(task, current_skill)
        iterations: list[HarnessIteration] = []

        for iteration_index in range(self.max_revisions + 1):
            feedback = self._direct_feedback(current_evaluation)
            revision = None
            if not self._pair_is_valid(current_evaluation):
                decision = "abstain"
                reason = "invalid_evaluation_for_unstructured_revision"
            elif iteration_index >= self.max_revisions:
                decision = "stop"
                reason = "revision_budget_exhausted"
            else:
                revision = self.reviser.revise(task, current_skill, feedback)
                revision.revised_skill.metadata["experiment_control"] = (
                    "unstructured_repeated_revision_terminal"
                )
                decision = "revise"
                reason = None

            iterations.append(
                HarnessIteration(
                    iteration_index=iteration_index,
                    skill=current_skill,
                    evaluation=current_evaluation,
                    diagnosis=feedback,
                    revision=revision,
                    revision_decision=decision,
                    abstention_reason=reason,
                )
            )
            if revision is None:
                break
            current_skill = revision.revised_skill
            current_evaluation = self.runner.evaluate(task, current_skill)

        return HarnessResult(
            task=task,
            initial_skill=initial_skill,
            iterations=iterations,
            selected_skill=current_skill,
            selected_evaluation=current_evaluation,
        )

    @staticmethod
    def _pair_is_valid(evaluation: PairedEvaluation) -> bool:
        return all(
            UnstructuredRepeatedRevisionLoop._trace_is_valid(trace)
            for trace in (evaluation.no_skill, evaluation.with_skill)
        )

    @staticmethod
    def _trace_is_valid(trace) -> bool:
        if trace.status == "timeout" or trace.metadata.get("timed_out"):
            return False
        if trace_outcome_score(trace) is None:
            return False
        if not trace.events and trace.tool_calls == 0:
            return False
        return True

    @staticmethod
    def _direct_feedback(evaluation: PairedEvaluation) -> DiagnosisReport:
        evidence: list[DiagnosisEvidence] = []
        seen: set[str] = set()
        for event in evaluation.with_skill.events:
            if event.kind.strip().lower() != "verifier":
                continue
            visible_parts = [
                value.strip()
                for value in (event.summary, event.evidence)
                if isinstance(value, str) and value.strip()
            ]
            snippet = "\n".join(dict.fromkeys(visible_parts))
            if not snippet or snippet in seen:
                continue
            seen.add(snippet)
            evidence.append(
                DiagnosisEvidence(
                    source="verifier",
                    snippet=snippet,
                    reason="Verifier-visible feedback passed directly to the unstructured rewriter.",
                )
            )
        if not evidence and evaluation.with_skill.outcome_summary.strip():
            evidence.append(
                DiagnosisEvidence(
                    source="benchmark",
                    snippet=evaluation.with_skill.outcome_summary.strip(),
                    reason="Benchmark-visible outcome passed directly to the unstructured rewriter.",
                )
            )
        return DiagnosisReport(
            labels=[],
            evidence=evidence,
            causal_judgment="",
            rewrite_targets=[],
            summary="Raw verifier-visible feedback; no SkillRevise diagnosis was produced.",
        )
