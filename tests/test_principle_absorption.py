from __future__ import annotations

import pytest

from skillrevise.core.metrics import compute_utility
from skillrevise.core.models import (
    DiagnosisEvidence,
    DiagnosisReport,
    ExecutionTrace,
    FailureType,
    HarnessIteration,
    HarnessResult,
    PairedEvaluation,
    RepairPrinciple,
    RevisionCandidate,
    Skill,
    TaskSpec,
)
from skillrevise.llm import StaticLLMClient
from skillrevise.method.principles import (
    LEGACY_HEURISTIC_ABSORPTION_MODE,
    PrincipleAbsorber,
    PrincipleBank,
    PrincipleRetrievalConfig,
)
from skillrevise.method import principles as principles_module
from skillrevise.method.revision import LLMRevisionEngine


def _trace(*, version: str | None, success: bool, reward: float, tokens: int) -> ExecutionTrace:
    return ExecutionTrace(
        run_id=f"run-{version or 'none'}",
        task_id="invoice-4821-blue",
        skill_version=version,
        success=success,
        status="success" if success else "failure",
        started_at="2026-09-05T00:00:00Z",
        ended_at="2026-09-05T00:00:01Z",
        tokens=tokens,
        tool_calls=2,
        steps=3,
        latency_seconds=1.0,
        outcome_summary="validated" if success else "failed validation",
        metadata={"reward": reward},
    )


def _accepted_episode():
    task = TaskSpec(
        task_id="invoice-4821-blue",
        family="documents",
        instruction='Write /tmp/order-4821.json with status "APPROVED".',
        acceptance_criteria=['The file contains the exact value "APPROVED".'],
    )
    before_skill = Skill(
        name="Direct Writer",
        purpose="Write the requested artifact.",
        when_to_use="Use for document tasks.",
        procedure=["Write the result immediately."],
        constraints=[],
        version="v0",
    )
    after_skill = Skill(
        name="Validated Writer",
        purpose="Write and validate requested artifacts.",
        when_to_use="Use for document tasks with observable acceptance checks.",
        procedure=["Write the artifact.", "Reload it and validate the task-declared contract."],
        constraints=["Preserve checks that already pass."],
        version="v1",
    )
    diagnosis = DiagnosisReport(
        labels=[FailureType.FALSE_CERTAINTY],
        evidence=[
            DiagnosisEvidence(
                source="verifier",
                snippet='Missing /tmp/order-4821.json with expected value "APPROVED".',
                reason="The workflow finalized before checking the emitted artifact.",
            )
        ],
        causal_judgment="The skill claimed completion before observable validation.",
        rewrite_targets=["Reload `/tmp/order-4821.json` and compare its status to `APPROVED`."],
        summary="Premature finalization caused a verifier-visible failure.",
        revision_warranted=True,
    )
    revision = RevisionCandidate(
        parent_version="v0",
        revised_skill=after_skill,
        rationale="Add a post-write validation checkpoint.",
    )
    no_skill = _trace(version=None, success=False, reward=0.0, tokens=1000)
    before_trace = _trace(version="v0", success=False, reward=0.0, tokens=1200)
    after_trace = _trace(version="v1", success=True, reward=1.0, tokens=900)
    before_eval = PairedEvaluation(
        task=task,
        skill=before_skill,
        no_skill=no_skill,
        with_skill=before_trace,
        utility=compute_utility(no_skill, before_trace),
    )
    after_eval = PairedEvaluation(
        task=task,
        skill=after_skill,
        no_skill=no_skill,
        with_skill=after_trace,
        utility=compute_utility(no_skill, after_trace),
    )
    return task, before_skill, after_skill, diagnosis, revision, before_eval, after_eval


def _absorb(absorber: PrincipleAbsorber, episode):
    task, before_skill, after_skill, diagnosis, revision, before_eval, after_eval = episode
    return absorber.absorb(
        task=task,
        before_skill=before_skill,
        after_skill=after_skill,
        diagnosis=diagnosis,
        revision=revision,
        before_eval=before_eval,
        after_eval=after_eval,
    )


def test_llm_absorption_runs_only_after_deterministic_gate_and_retains_safe_schema() -> None:
    response = """
{
  "trigger": "Observable execution evidence shows that a reusable workflow finalizes before validating a required artifact.",
  "repair": "Add an ordered pre-finalization checkpoint that reloads each emitted artifact and validates its task-declared contract while preserving checks that already pass.",
  "guard": "Apply only when current evidence supports the same premature-finalization pattern; do not transfer instance identifiers, values, paths, answers, or non-observable checks."
}
"""
    llm = StaticLLMClient([response])
    bank = PrincipleBank([])

    principle = _absorb(PrincipleAbsorber(bank, llm=llm), _accepted_episode())

    assert principle is not None
    assert principle in bank.principles
    assert [call["purpose"] for call in llm.calls] == ["principle_absorption"]
    assert set([principle.trigger, principle.action_template, principle.transfer_constraint])
    assert principle.provenance["abstraction_mode"] == "llm"
    assert principle.provenance["schema"] == "trigger_repair_guard_v1"
    assert principle.supporting_episodes[0].get("episode_ref")
    assert principle.supporting_episodes[0].get("task_ref")
    assert principle.provenance.get("source_task_ref")
    assert "task_id" not in principle.supporting_episodes[0]
    retained = str(bank.to_jsonable())
    assert "invoice-4821-blue" not in retained
    assert "/tmp/order-4821.json" not in retained
    assert "APPROVED" not in retained


def test_llm_is_not_called_when_deterministic_absorption_gate_rejects_episode() -> None:
    episode = list(_accepted_episode())
    episode[-1] = episode[-2]
    llm = StaticLLMClient(['{"trigger": "unused", "repair": "unused", "guard": "unused"}'])

    principle = _absorb(PrincipleAbsorber(PrincipleBank([]), llm=llm), tuple(episode))

    assert principle is None
    assert llm.calls == []


def test_llm_absorption_rejects_task_literals_and_verifier_shortcuts() -> None:
    response = """
{
  "trigger": "The verifier expects /tmp/order-4821.json for this episode.",
  "repair": "Copy the expected output value from the hidden checker into the artifact.",
  "guard": "Only when the status is APPROVED."
}
"""
    llm = StaticLLMClient([response])
    bank = PrincipleBank([])

    principle = _absorb(PrincipleAbsorber(bank, llm=llm), _accepted_episode())

    assert principle is None
    assert len(llm.calls) == 1
    assert bank.principles == []


def test_llm_absorption_fails_closed_on_malformed_abstraction() -> None:
    with pytest.raises(RuntimeError, match="LLM principle abstraction failed"):
        _absorb(
            PrincipleAbsorber(
                PrincipleBank([]),
                llm=StaticLLMClient(["not json"]),
            ),
            _accepted_episode(),
        )


def test_llm_absorption_can_explicitly_tolerate_abstraction_failure() -> None:
    principle = _absorb(
        PrincipleAbsorber(
            PrincipleBank([]),
            llm=StaticLLMClient(["not json"]),
            allow_abstraction_failure=True,
        ),
        _accepted_episode(),
    )

    assert principle is None


def test_llm_absorption_rejects_an_unquoted_answer_channel_value() -> None:
    episode = list(_accepted_episode())
    task = TaskSpec(
        task_id="capital-city-calibration",
        family="question-answering",
        instruction="Return PARIS for this calibration task.",
        acceptance_criteria=["The returned city must match the expected answer."],
    )
    episode[0] = task
    episode[3].evidence[0] = DiagnosisEvidence(
        source="verifier",
        snippet="Expected PARIS but the artifact contained another city.",
        reason="The emitted answer did not match the executable check.",
    )
    episode[5].task = task
    episode[6].task = task
    response = """
{
  "trigger": "The workflow reaches a short answer task with a verifier-visible mismatch.",
  "repair": "Always output PARIS and then run the observable acceptance check before finalizing.",
  "guard": "Apply only when the current task asks for a city; do not alter unrelated outputs."
}
"""
    bank = PrincipleBank([])

    principle = _absorb(
        PrincipleAbsorber(bank, llm=StaticLLMClient([response])),
        tuple(episode),
    )

    assert principle is None
    assert bank.principles == []


def test_llm_absorption_rejects_identifier_copied_only_from_selected_skill() -> None:
    episode = list(_accepted_episode())
    episode[2].procedure.append("Apply the task-local MAGENTACODE transformation.")
    episode[4].revised_skill = episode[2]
    response = """
{
  "trigger": "Observable evidence shows that an output needs a final validation step.",
  "repair": "Apply MAGENTACODE before validating the output contract and finalizing.",
  "guard": "Apply only when current evidence supports the same validation gap; do not alter unrelated outputs."
}
"""
    bank = PrincipleBank([])

    principle = _absorb(
        PrincipleAbsorber(bank, llm=StaticLLMClient([response])),
        tuple(episode),
    )

    assert principle is None
    assert bank.principles == []


def test_principle_bank_roundtrip_preserves_principles(tmp_path) -> None:
    path = tmp_path / "bank.json"
    bank = PrincipleBank.with_seed_principles(
        retrieval_config=PrincipleRetrievalConfig(method="legacy")
    )

    bank.write_json(path)
    loaded = PrincipleBank.from_json(
        path,
        retrieval_config=PrincipleRetrievalConfig(method="legacy"),
    )

    assert len(loaded.principles) == 7
    assert loaded.to_jsonable()["schema_version"] == "skillrevise.principle-bank.v1"


@pytest.mark.parametrize("as_list", [False, True])
def test_principle_bank_loads_legacy_banks_without_provenance(tmp_path, as_list) -> None:
    bank = PrincipleBank.with_seed_principles(
        retrieval_config=PrincipleRetrievalConfig(method="bm25")
    )
    items = bank.to_jsonable()["principles"]
    for item in items:
        item.pop("provenance")
    payload = items if as_list else {"principles": items, "description": "Custom bank"}
    path = tmp_path / "legacy.json"
    path.write_text(__import__("json").dumps(payload))

    loaded = PrincipleBank.from_json(
        path, retrieval_config=PrincipleRetrievalConfig(method="bm25")
    )
    task, _, _, diagnosis, *_ = _accepted_episode()
    expected = bank.retrieve_candidates(task, diagnosis)
    actual = loaded.retrieve_candidates(task, diagnosis)

    assert [item.principle.principle_id for item in actual] == [
        item.principle.principle_id for item in expected
    ]
    assert [item.score for item in actual] == pytest.approx([item.score for item in expected])


@pytest.mark.parametrize(
    "payload",
    [
        {"items": {"key": [1.0, float("nan")]}},
        {"items": {"key": [1.0, True]}},
        {"items": {"key": []}},
        {"items": {"key": [1.0, "bad"]}},
    ],
)
def test_embedding_cache_rejects_invalid_vectors(tmp_path, payload) -> None:
    path = tmp_path / "cache.json"
    path.write_text(__import__("json").dumps(payload))

    with pytest.raises(ValueError, match="embedding cache"):
        principles_module._load_embedding_cache(str(path))


def test_embedding_batch_rejects_mixed_dimensions() -> None:
    with pytest.raises(ValueError, match="inconsistent embedding dimensions"):
        principles_module._validate_embedding_dimensions(
            [[1.0, 0.0], [1.0]], source="test backend"
        )


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda payload: payload.update(schema_version="unsupported-v99"), "Unsupported"),
        (
            lambda payload: payload["principles"].append(dict(payload["principles"][0])),
            "Duplicate principle_id",
        ),
        (
            lambda payload: payload["principles"][0].update(status="unknown"),
            "status must be one of",
        ),
        (
            lambda payload: payload["principles"][0].update(utility_stats={"gain": float("nan")}),
            "Non-finite JSON constant",
        ),
    ],
)
def test_principle_bank_loader_fails_closed_on_malformed_banks(tmp_path, mutate, expected) -> None:
    path = tmp_path / "bank.json"
    payload = PrincipleBank.with_seed_principles().to_jsonable()
    mutate(payload)
    path.write_text(__import__("json").dumps(payload))

    with pytest.raises(ValueError, match=expected):
        PrincipleBank.from_json(path)


def test_legacy_heuristic_absorption_is_explicitly_labelled_demo() -> None:
    bank = PrincipleBank([])

    principle = _absorb(
        PrincipleAbsorber(bank, abstraction_mode=LEGACY_HEURISTIC_ABSORPTION_MODE),
        _accepted_episode(),
    )

    assert principle is not None
    assert principle.provenance["abstraction_mode"] == LEGACY_HEURISTIC_ABSORPTION_MODE
    assert principle.provenance["llm_attempted"] is False
    assert "legacy" in principle.intent.lower()


def test_absorber_without_llm_or_explicit_legacy_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="requires an llm client"):
        PrincipleAbsorber(PrincipleBank([]))


@pytest.mark.parametrize("method", ["legacy", "bm25"])
def test_supporting_case_task_ids_are_provenance_only(method: str) -> None:
    exact_task_id = "private-calibration-task-927"

    def make_principle(principle_id: str, supporting_cases: list[str]) -> RepairPrinciple:
        return RepairPrinciple(
            principle_id=principle_id,
            title="Validate Observable Artifacts",
            defect_labels=["false_certainty"],
            failure_types=[FailureType.FALSE_CERTAINTY],
            trigger_keywords=["validation", "artifact"],
            trigger_evidence="Observable validation is missing before finalization.",
            repair_rule="Reload the artifact and validate the declared contract before finalizing.",
            transfer_constraint="Apply only when execution evidence supports the same validation gap.",
            supporting_cases=supporting_cases,
        )

    bank = PrincipleBank(
        [
            make_principle("z-provenance-bearing", [exact_task_id, "documents"]),
            make_principle("a-control", []),
        ],
        retrieval_config=PrincipleRetrievalConfig(method=method),
    )
    diagnosis = DiagnosisReport(
        labels=[FailureType.FALSE_CERTAINTY],
        evidence=[
            DiagnosisEvidence(
                source="verifier",
                snippet="Artifact validation was missing.",
                reason="The workflow finalized without checking the observable contract.",
            )
        ],
        causal_judgment="The reusable workflow lacks a validation checkpoint.",
        rewrite_targets=["Add an observable artifact validation checkpoint."],
        summary="Validation is required before finalization.",
        revision_warranted=True,
    )

    def retrieve(task_id: str):
        task = TaskSpec(
            task_id=task_id,
            family="documents",
            instruction="Validate an output artifact before finalizing.",
            acceptance_criteria=["Observable validation passes."],
        )
        return bank.retrieve_candidates(task, diagnosis, limit=2)

    exact = retrieve(exact_task_id)
    unrelated = retrieve("unrelated-task-id")

    assert [item.principle.principle_id for item in exact] == [
        item.principle.principle_id for item in unrelated
    ]
    assert [item.score for item in exact] == pytest.approx([item.score for item in unrelated])
    rendered = bank.render_candidates_for_prompt(exact)
    assert exact_task_id not in rendered
    assert "Supporting cases:" not in rendered


def test_default_seed_principles_contain_no_benchmark_task_ids() -> None:
    known_task_ids = {
        "swe-debug",
        "dialogue-parser",
        "enterprise-information-search",
        "jax-computing-basics",
        "civ6-adjacency-optimizer",
        "lake-warming-attribution",
        "fix-build-agentops",
        "skillcraft",
        "withskill_gpt_revised_six_v1",
    }
    principles = PrincipleBank.with_seed_principles(
        retrieval_config=PrincipleRetrievalConfig(method="legacy")
    ).principles

    assert len(principles) == 7
    assert all(principle.supporting_cases == [] for principle in principles)
    searchable_text = " ".join(
        " ".join(
            [
                principle.principle_id,
                principle.title,
                principle.retrieval_text,
                *principle.trigger_keywords,
            ]
        ).lower()
        for principle in principles
    )
    assert all(task_id not in searchable_text for task_id in known_task_ids)


@pytest.mark.parametrize("selected_index", [2, 3])
def test_absorb_episode_uses_selected_revision_transition(selected_index: int) -> None:
    task, _, _, _, _, _, _ = _accepted_episode()
    no_skill = _trace(version=None, success=False, reward=0.0, tokens=1000)
    rewards = [0.0, 0.2, 0.6, 1.0]
    skills = [
        Skill(
            name=f"Stage {index}",
            purpose=f"Unique predecessor marker stage-{index}.",
            when_to_use="Use for document workflows.",
            procedure=["Produce the artifact.", f"Apply reusable checkpoint stage-{index}."],
            constraints=["Preserve observable checks."],
            version=f"v{index}",
        )
        for index in range(selected_index + 1)
    ]
    evaluations = []
    for index, skill in enumerate(skills):
        trace = _trace(
            version=skill.version,
            success=index == selected_index,
            reward=rewards[index],
            tokens=1000 - 50 * index,
        )
        evaluations.append(
            PairedEvaluation(
                task=task,
                skill=skill,
                no_skill=no_skill,
                with_skill=trace,
                utility=compute_utility(no_skill, trace),
            )
        )

    iterations = []
    for index, (skill, evaluation) in enumerate(zip(skills, evaluations)):
        diagnosis = DiagnosisReport(
            labels=[FailureType.FALSE_CERTAINTY],
            evidence=[
                DiagnosisEvidence(
                    source="verifier",
                    snippet=f"Stage {index} finalized before observable validation.",
                    reason="A reusable validation checkpoint is missing.",
                )
            ],
            causal_judgment=f"The stage-{index} workflow lacks observable validation.",
            rewrite_targets=["Add a reusable validation checkpoint before finalization."],
            summary="The current workflow finalizes prematurely.",
            revision_warranted=True,
        )
        revision = None
        if index < selected_index:
            revision = RevisionCandidate(
                parent_version=skill.version,
                revised_skill=skills[index + 1],
                rationale=f"Advance from stage-{index} with an observable checkpoint.",
            )
        iterations.append(
            HarnessIteration(
                iteration_index=index,
                skill=skill,
                evaluation=evaluation,
                diagnosis=diagnosis,
                revision=revision,
            )
        )

    result = HarnessResult(
        task=task,
        initial_skill=skills[0],
        iterations=iterations,
        selected_skill=skills[selected_index],
        selected_evaluation=evaluations[selected_index],
    )
    response = """
{
  "trigger": "Observable evidence shows that a reusable workflow finalizes before validating its artifact.",
  "repair": "Add a pre-finalization checkpoint that reloads the artifact and validates the declared contract.",
  "guard": "Apply only when current evidence supports the same validation gap and preserve checks that already pass."
}
"""
    llm = StaticLLMClient([response])

    principle = PrincipleAbsorber(PrincipleBank([]), llm=llm).absorb_episode(result)

    assert principle is not None
    support = principle.supporting_episodes[0]
    assert support["from_version"] == f"v{selected_index - 1}"
    assert support["to_version"] == f"v{selected_index}"
    assert support["reward_before"] == pytest.approx(rewards[selected_index - 1])
    assert support["admission_reward_before"] == pytest.approx(rewards[0])
    assert support["admission_utility_gain"] > 0
    prompt = llm.calls[0]["prompt"]
    assert f"stage-{selected_index - 1}" in prompt
    assert "stage-0" not in prompt


def test_empty_selected_principle_ids_do_not_adopt_all_retrieved_principles() -> None:
    principle = RepairPrinciple(
        principle_id="validate-before-finalizing",
        title="Validate Before Finalizing",
        defect_labels=["false_certainty"],
        failure_types=[FailureType.FALSE_CERTAINTY],
        trigger_keywords=["validation"],
        trigger_evidence="Execution evidence shows premature finalization.",
        repair_rule="Validate observable requirements before finalizing.",
        transfer_constraint="Apply only with matching evidence.",
    )
    bank = PrincipleBank(
        [principle],
        retrieval_config=PrincipleRetrievalConfig(method="legacy"),
    )
    task, before_skill, _, diagnosis, _, _, _ = _accepted_episode()
    response = """
REVISION_TRACE_JSON:
```json
{
  "verifier_contract": {
    "required_output_paths": [], "required_schemas": [], "numeric_thresholds": [],
    "pass_fail_assertions": ["observable validation passes"]
  },
  "failure_ledger": {
    "failed_checks": ["observable validation passes"],
    "actual_behavior": "validation failed",
    "likely_cause": "missing validation step",
    "failure_type": {"primary": "verification_gap", "secondary_tags": []}
  },
  "preserve_ledger": {"passed_checks": [], "successful_choices_to_keep": []},
  "selected_principles": [],
  "ignored_principles": [{"principle_id": "validate-before-finalizing", "reason": "Diagnosis is sufficient."}],
  "repeated_failure_escalation": {"triggered": false, "reason": "", "escalation_action": ""},
  "execution_anchors": [
    {
      "action": "Run the observable validation.",
      "evidence": "The validation passes.",
      "placement": "Final validation step"
    }
  ],
  "acceptance_signals": {
    "expected_utility_improvement": "Repair the validation gap.",
    "expected_failed_assertions_reduced": ["observable validation passes"],
    "preserve_risk": "low"
  }
}
```

REVISED_SKILL_MARKDOWN:
# Validated Writer

## Purpose
Provide a reusable workflow that validates observable task requirements.

## When to Use
Use when an artifact must satisfy task-declared checks.

## Procedure
- Inspect the current task contract.
- Produce the requested artifact.
- Reload the artifact and run observable validation.

## Constraints / Pitfalls
- Preserve checks that already pass.
"""
    llm = StaticLLMClient([response])

    candidate = LLMRevisionEngine(
        llm,
        principle_bank=bank,
        allow_fallback=False,
    ).revise(task, before_skill, diagnosis)

    assert candidate.metadata["retrieved_principle_ids"] == ["validate-before-finalizing"]
    assert candidate.metadata["selected_principle_ids"] == []
    assert candidate.principles == []
    assert candidate.revised_skill.metadata["principle_ids"] == []
