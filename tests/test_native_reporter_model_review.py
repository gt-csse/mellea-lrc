"""Review saved reporter candidates without live provider requests."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from mellea_lrc.courtlistener import (
    CourtListenerCitationLookup,
    CourtListenerOpinionCluster,
    CourtListenerOpinionClusterCitation,
)
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.judgments import IdentityVerdict, MatchResult
from mellea_lrc.model.citations.reporter_review import ReporterReviewDecision
from mellea_lrc.workflows import grow_roots, retrieve_reporter_root_evidence
from mellea_lrc.workflows.judge_reporter_roots_rule import judge_reporter_roots_rule
from mellea_lrc.workflows.reporter_mellea import MelleaReporterReviewer
from mellea_lrc.workflows.review_reporter_roots import ReporterReviewContext, review_reporter_roots


class _Client:
    def __init__(self, candidates):
        self.candidates = candidates

    def lookup_citation(self, volume, reporter, page):
        return CourtListenerCitationLookup(
            f"{volume} {reporter} {page}", 200 if len(self.candidates) == 1 else 300, self.candidates
        )

    def get_docket(self, docket_id):
        pytest.fail(f"Unexpected docket retrieval for {docket_id}")


def _sources(*candidates, text="Alpha Company v. Beta, 123 F.3d 456 (2d Cir. 2000)."):
    document = Document.from_preprocessed(
        PreprocessedDocument(
            text=text,
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
        )
    )
    evidence = retrieve_reporter_root_evidence(grow_roots(document), client=_Client(candidates))
    return judge_reporter_roots_rule(evidence)


def _candidate(*, case_name="Alpha Company v. Beta", date_filed="2000", citations=()):
    return CourtListenerOpinionCluster(
        case_name=case_name, court_id="ca2", date_filed=date_filed, citations=citations
    )


def _field(*, action="keep", quote=None, result="match"):
    return dict(action=action, quote=quote, result=result, reason="Compared the supplied evidence")


def _decision(*, selected=0, date_result="match", name="Alpha Company", name_quote=None):
    payload = {
        "selected_candidate_index": selected,
        "reason": "The reporter locator and the saved index identify the record being assessed",
        "case_name": {
            **_field(action="replace" if name_quote else "keep", quote=name_quote),
            "normalized": {
                "kind": "adversarial",
                "plaintiff": name,
                "defendant": "Beta",
                "subject": None,
                "partial": None,
            },
        },
        "court": _field(),
        "date": _field(result=date_result),
    }
    if selected is None:
        for field in ("case_name", "court", "date"):
            payload[field]["result"] = "unavailable"
    return ReporterReviewDecision.model_validate(payload)


class _Reviewer:
    def __init__(self, decision):
        self.decision = decision
        self.contexts = []

    async def __call__(self, context):
        self.contexts.append(context)
        return self.decision


def test_unique_review_appends_grounded_reading_and_records_mismatch():
    source = _sources(
        _candidate(date_filed="1999"),
        text="Alpha  Company v. Beta, 123 F.3d 456 (2d Cir. 2000).",
    )
    checkpoints = []
    reviewer = _Reviewer(_decision(name_quote="Alpha Company v. Beta", date_result="mismatch"))
    result = asyncio.run(review_reporter_roots(source, reviewer=reviewer, checkpoint=checkpoints.append))

    assert len(reviewer.contexts) == 1
    (root,) = result.roots
    reading = root.case_name[-1]
    assert reading.quote == "Alpha  Company v. Beta"
    assert result.text[reading.span.start : reading.span.end] == reading.quote
    assert reading.get_normalized().plaintiff == "Alpha Company"
    assert root.case_name[:-1] == source.roots[0].case_name
    assert root.case_name_judgments[-1].reading_index == len(root.case_name) - 1
    assert root.date_judgments[-1].result is MatchResult.MISMATCH
    assert root.identity_judgments[-1].verdict is IdentityVerdict.WRONG_IDENTITY
    assert root.reporter_model_review.decision.selected_candidate_index == 0

    restored = Document.model_validate_json(result.model_dump_json())
    assert restored == result
    first, last = checkpoints
    assert restored.get_substage(source.substage_runs[-1]) == source
    assert restored.get_substage(first.substage_runs[-1]) == first
    assert asyncio.run(review_reporter_roots(first, reviewer=reviewer)) == last
    assert len(reviewer.contexts) == 1


@pytest.mark.parametrize("selected", [1, None])
def test_ambiguous_follow_up_keeps_candidates_and_supports_null_selection(selected):
    candidate = _candidate()
    source = _sources(candidate, candidate)
    reviewer = _Reviewer(_decision(selected=selected, name_quote="Alpha Company v. Beta"))
    result = asyncio.run(review_reporter_roots(source, reviewer=reviewer))
    assert len(reviewer.contexts) == 1
    (context,) = reviewer.contexts
    assert all(entry.passed_rules for entry in context.candidates)
    (root,) = result.roots
    assert root.reporter_model_review.decision.selected_candidate_index == selected
    assert root.case_name[-1].node_id == root.reporter_model_review.node_id
    if selected is None:
        assert root.case_name_judgments == source.roots[0].case_name_judgments
        assert root.identity_judgments == ()
    else:
        assert root.case_name_judgments[-1].candidate_index == 1
        assert root.identity_judgments[-1].verdict is IdentityVerdict.CORRECT_IDENTITY


@pytest.mark.parametrize(
    ("decision", "error"),
    [
        (_decision(selected=4), "Select candidate 0"),
        (_decision(name_quote="2d Cir."), "allowed filing window"),
        (_decision(name="Fabricated LLC"), "supported by the filing quote"),
        (_decision(date_result="unavailable"), "both have evidence"),
    ],
)
def test_injected_review_cannot_bypass_grounding_and_semantics(decision, error):
    source = _sources(_candidate(date_filed="1999"))
    result = asyncio.run(review_reporter_roots(source, reviewer=_Reviewer(decision)))
    (root,) = result.roots
    assert root.reporter_model_review.decision is None
    assert error in root.reporter_model_review.failure_reason
    assert root.case_name == source.roots[0].case_name
    assert root.date_judgments == source.roots[0].date_judgments
    assert root.identity_judgments == ()


def test_review_does_not_confirm_identity_when_listed_locator_contradicts_lookup():
    listed = CourtListenerOpinionClusterCitation("999", "F.3d", "999")
    source = _sources(_candidate(citations=(listed,)))
    result = asyncio.run(review_reporter_roots(source, reviewer=_Reviewer(_decision())))
    (root,) = result.roots
    assert root.reporter_model_review.decision is not None
    assert root.identity_judgments == ()


def test_admitted_root_needs_no_model_or_configuration(monkeypatch):
    monkeypatch.delenv("MELLEA_LRC_LLM_MODEL", raising=False)
    source = _sources(_candidate())
    result = asyncio.run(review_reporter_roots(source))
    assert result.roots == source.roots
    assert len(result.substage_runs) == len(source.substage_runs) + 2


def test_mellea_requirement_reports_bad_json_and_missing_evidence(monkeypatch, tmp_path):
    from mellea_lrc import llm
    from mellea_lrc.llm.journal import ReviewJournal

    source = _sources(_candidate(date_filed="1999"))
    context = ReporterReviewContext.from_document(source, source.roots[0])
    accepted = _decision(date_result="mismatch").model_dump_json()
    unknown = _decision(date_result="unavailable").model_dump_json()

    async def fake_instruct(session, spec, *, strategy, model_options):
        assert strategy.loop_budget == 3
        assert model_options["max_tokens"] == 8000
        assert spec.output_format is ReporterReviewDecision
        evidence = json.loads(spec.user_variables["evidence"])
        assert evidence["candidates"][0]["opinion_court_name"]
        (requirement,) = spec.requirements
        outputs = [SimpleNamespace(value=value) for value in ("{", unknown, accepted)]
        validations = [
            requirement.validation_fn(SimpleNamespace(last_output=lambda output=output: output))
            for output in outputs
        ]
        assert [validation.as_bool() for validation in validations] == [False, False, True]
        assert "JSON" in validations[0].reason
        assert "both have evidence" in validations[1].reason
        return SimpleNamespace(
            success=True,
            sample_generations=outputs,
            sample_validations=[[(requirement, validation)] for validation in validations],
            result_index=2,
            result=outputs[-1],
        )

    monkeypatch.setattr(llm, "run_instruct_ivr", fake_instruct)
    reviewer = MelleaReporterReviewer(session=object())
    with ReviewJournal(tmp_path, run_fingerprint="same source and validated settings"):
        result = asyncio.run(reviewer(context))

    async def unexpected_request(*args, **kwargs):
        pytest.fail("A complete saved reporter review must replay before a model request")

    monkeypatch.setattr(llm, "run_instruct_ivr", unexpected_request)
    with ReviewJournal(tmp_path, run_fingerprint="same source and validated settings"):
        assert asyncio.run(MelleaReporterReviewer(session=object())(context)) == result
    assert result.decision.date.result is MatchResult.MISMATCH
    assert len(result.attempts) == 3
    assert "both have evidence" in result.attempts[1].failures[0]
