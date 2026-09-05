from __future__ import annotations

from collections.abc import Sequence

from skillrevise.method.authoring import SkillAuthor
from skillrevise.method.diagnosis import Diagnoser
from skillrevise.core.metrics import trace_outcome_score
from skillrevise.core.models import (
    DiagnosisReport,
    ExecutionTrace,
    HarnessIteration,
    HarnessResult,
    PairedEvaluation,
    RepairPrinciple,
    Skill,
    TaskSpec,
)
from skillrevise.method.principles import PrincipleAbsorber
from skillrevise.method.revision import RevisionEngine
from skillrevise.core.runner import PairedRunner


class HarnessLoop:
    _EXECUTION_EVIDENCE_SOURCES = frozenset({"trace", "verifier", "benchmark", "comparison"})
    def __init__(
        self,
        *,
        author: SkillAuthor,
        runner: PairedRunner,
        diagnoser: Diagnoser,
        reviser: RevisionEngine,
        max_revisions: int = 3,
        principle_absorber: PrincipleAbsorber | None = None,
        continue_after_non_improving_revision: bool = True,
        require_diagnosis_for_revision: bool = True,
        terminal_on_success: bool = True,
        stop_on_success: bool | None = None,
    ) -> None:
        self.author = author
        self.runner = runner
        self.diagnoser = diagnoser
        self.reviser = reviser
        self.max_revisions = max_revisions
        self.principle_absorber = principle_absorber
        self.absorbed_principles: list[RepairPrinciple] = []
        if not continue_after_non_improving_revision:
            raise ValueError(
                "The camera-ready lifecycle always advances the search state to the latest evaluated candidate; "
                "continue_after_non_improving_revision=False is no longer supported."
            )
        # Retained as a read-only compatibility attribute. The search path
        # always advances to the latest evaluated candidate; best selection is
        # tracked independently below.
        self.continue_after_non_improving_revision = continue_after_non_improving_revision
        self.require_diagnosis_for_revision = require_diagnosis_for_revision
        if stop_on_success is not None:
            terminal_on_success = stop_on_success
        self.terminal_on_success = terminal_on_success
        # Keyword/property alias used by the CLI and older experiment configs.
        self.stop_on_success = terminal_on_success

    def run_task(self, task: TaskSpec, *, heldout_tasks: Sequence[TaskSpec] | None = None) -> HarnessResult:
        initial_skill = self.author.author(task)
        iterations: list[HarnessIteration] = []

        current_skill = initial_skill
        current_eval = self.runner.evaluate(task, current_skill, transfer_tasks=heldout_tasks)
        best_skill = current_skill
        best_eval = current_eval

        for iteration_index in range(self.max_revisions + 1):
            revision = None
            if self.terminal_on_success and self._is_terminal_success(current_eval):
                revision_decision = "stop"
                abstention_reason = "terminal_success"
                diagnosis = self._skipped_diagnosis(abstention_reason)
            elif iteration_index >= self.max_revisions:
                revision_decision = "stop"
                abstention_reason = "revision_budget_exhausted"
                diagnosis = self._skipped_diagnosis(abstention_reason)
            else:
                diagnosis = self.diagnoser.diagnose(task, current_skill, current_eval)
                revision_decision, abstention_reason = self._revision_decision(current_eval, diagnosis)
                if revision_decision == "revise":
                    revision = self.reviser.revise(task, current_skill, diagnosis)

            iterations.append(
                HarnessIteration(
                    iteration_index=iteration_index,
                    skill=current_skill,
                    evaluation=current_eval,
                    diagnosis=diagnosis,
                    revision=revision,
                    revision_decision=revision_decision,
                    abstention_reason=abstention_reason,
                )
            )

            if revision is None:
                break

            candidate_eval = self.runner.evaluate(task, revision.revised_skill, transfer_tasks=heldout_tasks)
            if self._is_better(candidate_eval, best_eval):
                best_skill = revision.revised_skill
                best_eval = candidate_eval

            # Search state follows the latest candidate even when utility falls;
            # deployment state remains the strictly better measured incumbent.
            current_skill = revision.revised_skill
            current_eval = candidate_eval

        result = HarnessResult(
            task=task,
            initial_skill=initial_skill,
            iterations=iterations,
            selected_skill=best_skill,
            selected_evaluation=best_eval,
        )
        self._absorb_episode_if_enabled(result)
        return result

    def _is_better(self, candidate: PairedEvaluation, incumbent: PairedEvaluation) -> bool:
        candidate_is_valid = self._has_selectable_evaluation(candidate)
        if not candidate_is_valid:
            return False
        incumbent_is_valid = self._has_selectable_evaluation(incumbent)
        if not incumbent_is_valid:
            return True
        # Measured candidates replace the incumbent only on strict utility
        # improvement.  Success or efficiency must not break a utility tie.
        return candidate.utility.overall_score > incumbent.utility.overall_score

    def _has_selectable_evaluation(self, evaluation: PairedEvaluation) -> bool:
        return self._has_selectable_trace(evaluation.no_skill) and self._has_selectable_trace(
            evaluation.with_skill
        )

    def _has_selectable_trace(self, trace: ExecutionTrace) -> bool:
        if self._trace_timed_out(trace):
            return False
        if trace_outcome_score(trace) is None:
            return False
        if not trace.events and trace.tool_calls == 0:
            return False
        return True

    def _trace_timed_out(self, trace: ExecutionTrace) -> bool:
        return bool(trace.metadata.get("timed_out")) or trace.status == "timeout"

    def _is_valid_for_revision(self, evaluation: PairedEvaluation) -> bool:
        return self._has_selectable_evaluation(evaluation)

    def _is_terminal_success(self, evaluation: PairedEvaluation) -> bool:
        return evaluation.with_skill.success and self._has_selectable_evaluation(evaluation)

    def _revision_decision(
        self, evaluation: PairedEvaluation, diagnosis: DiagnosisReport
    ) -> tuple[str, str | None]:
        if not self._is_valid_for_revision(evaluation):
            return "abstain", "invalid_evaluation_for_revision"
        if not self.require_diagnosis_for_revision:
            return "revise", None

        if diagnosis.revision_warranted is not True:
            return "abstain", "diagnosis_gate_revision_not_warranted"

        missing: list[str] = []
        if not diagnosis.labels:
            missing.append("labels")
        if not diagnosis.evidence:
            missing.append("evidence")
        elif not any(
            item.source.strip().lower() in self._EXECUTION_EVIDENCE_SOURCES
            and item.snippet.strip()
            and item.reason.strip()
            for item in diagnosis.evidence
        ):
            missing.append("execution_evidence")
        if not diagnosis.causal_judgment.strip():
            missing.append("causal_judgment")
        if missing:
            return "abstain", f"diagnosis_gate_missing:{','.join(missing)}"
        return "revise", None

    def _should_revise(self, evaluation: PairedEvaluation, diagnosis: DiagnosisReport) -> bool:
        """Compatibility wrapper for callers that still probe the old boolean gate."""

        if self.terminal_on_success and self._is_terminal_success(evaluation):
            return False
        decision, _ = self._revision_decision(evaluation, diagnosis)
        return decision == "revise"

    def _skipped_diagnosis(self, reason: str) -> DiagnosisReport:
        return DiagnosisReport(
            labels=[],
            evidence=[],
            causal_judgment="",
            rewrite_targets=[],
            summary=f"Diagnosis skipped: {reason}.",
        )

    def _absorb_episode_if_enabled(self, result: HarnessResult) -> None:
        if self.principle_absorber is None:
            return
        absorbed = self.principle_absorber.absorb_episode(result)
        if absorbed is not None:
            self.absorbed_principles.append(absorbed)
