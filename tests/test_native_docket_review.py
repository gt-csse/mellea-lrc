"""Exercise docket model review with local search and reviewer fixtures."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mellea_lrc.courtlistener import CourtListenerError
from mellea_lrc.courtlistener.search import normalize_search_payload
from mellea_lrc.govinfo import GovInfoSearchPage
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.docket_review import DocketReviewDecision, DocketReviewSkip
from mellea_lrc.model.citations.judgments import IdentityVerdict, MatchResult
from mellea_lrc.workflows import grow_roots, retrieve_docket_root_evidence, retrieve_govinfo_docket_evidence
from mellea_lrc.workflows.docket_mellea import MelleaDocketReviewer
from mellea_lrc.workflows.docket_review_context import DocketReviewContext
from mellea_lrc.workflows.review_docket_roots import (
    docket_roots_for_govinfo,
    judge_docket_root_identities,
    review_courtlistener_docket_roots,
    review_govinfo_docket_roots,
)


class _CourtListener:
    def __init__(self, *, records=(), opinion=False, failure=None):
        self.records = tuple(records)
        self.opinion = opinion
        self.failure = failure

    def search(self, query, search_type, cursor=None):
        if self.failure is not None:
            raise self.failure
        results = self.records if search_type == ("o" if self.opinion else "d") else ()
        return normalize_search_payload(
            {"count": len(results), "results": list(results)},
            query=query,
            search_type=search_type,
            semantic=False,
        )


class _GovInfo:
    def __init__(self, records):
        self.records = tuple(records)

    def search(self, query, **kwargs):
        payload = {"results": list(self.records), "count": len(self.records)}
        return GovInfoSearchPage(payload, self.records, len(self.records), None)


class _Reviewer:
    def __init__(self, decision):
        self.decision = decision
        self.contexts = []

    async def __call__(self, context):
        self.contexts.append(context)
        return self.decision


def _source(text="Acme Company v. Reed, Case No. 2:31-cv-45821 (D. Mass. July 6, 2032).", *, client):
    document = Document.from_preprocessed(
        PreprocessedDocument(
            text=text,
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
        )
    )
    return retrieve_docket_root_evidence(grow_roots(document), client=client)


def _record(*, case_name="Acme Company v. Reed", filed="2031-10-04"):
    return {
        "id": 177,
        "caseNameFull": case_name,
        "court_id": "mad",
        "docketNumber": "2:31-cv-45821",
        "dateFiled": filed,
    }


def _field(result="match", *, quote=None):
    return {
        "action": "keep" if quote is None else "replace",
        "quote": quote,
        "result": result,
        "reason": "Compare the filing and record evidence",
    }


def _decision(
    index=0,
    *,
    number_quote=None,
    name_quote=None,
    plaintiff="Acme Company",
    date_result="match",
    name_result="match",
    court_result="match",
):
    payload = {
        "selected_candidate_index": index,
        "reason": "Review the case record identified by the saved candidate index",
        "docket_number": _field(quote=number_quote),
        "case_name": {
            **_field(name_result, quote=name_quote),
            "normalized": {
                "kind": "adversarial",
                "plaintiff": plaintiff,
                "defendant": "Reed",
                "subject": None,
                "partial": None,
            },
        },
        "court": _field(court_result),
        "date": _field(date_result),
    }
    if index is None:
        for field in ("docket_number", "case_name", "court", "date"):
            payload[field]["result"] = "unavailable"
    return DocketReviewDecision.model_validate(payload)


def test_courtlistener_uses_saved_indices_and_preserves_atomic_checkpoints():
    source = _source(client=_CourtListener(records=[{"id": 99, "docketNumber": "99-xxx-000"}, _record()]))
    reviewer = _Reviewer(_decision(1))
    checkpoints = []
    reviewed = asyncio.run(
        review_courtlistener_docket_roots(source, reviewer=reviewer, checkpoint=checkpoints.append)
    )
    assert len(reviewer.contexts) == 1
    (candidate,) = reviewer.contexts[0].candidates
    assert candidate.candidate_index == 1
    assert candidate.date_kind == "case_initiation"
    assert reviewed.roots[0].identity_judgments == ()
    assert docket_roots_for_govinfo(reviewed) == ()
    fallback = asyncio.run(review_govinfo_docket_roots(reviewed, checkpoint=checkpoints.append))
    judged = judge_docket_root_identities(fallback, checkpoint=checkpoints.append)
    assert judged.roots[0].identity_judgments[-1].verdict is IdentityVerdict.CORRECT_IDENTITY
    restored = Document.model_validate_json(judged.model_dump_json())
    assert restored == judged
    assert restored.get_substage(source.substage_runs[-1]) == source
    assert all(restored.get_substage(item.substage_runs[-1]) == item for item in checkpoints)
    assert asyncio.run(review_courtlistener_docket_roots(restored, reviewer=reviewer)) == restored
    assert len(reviewer.contexts) == 1

    tampered = judged.model_dump(mode="json")
    tampered["citations"][0]["docket_lookup_review"]["decision"]["selected_candidate_index"] = 0
    with pytest.raises(ValidationError, match="outside its saved shortlist"):
        Document.model_validate(tampered)


@pytest.mark.parametrize(
    ("opinion", "filed", "expected"),
    [(False, "2033-01-01", "mismatch"), (True, "2031-09-01", "mismatch"), (True, "2032-07-06", "match")],
)
def test_case_initiation_and_opinion_dates_have_distinct_semantics(opinion, filed, expected):
    source = _source(client=_CourtListener(records=[_record(filed=filed)], opinion=opinion))
    rejected = asyncio.run(
        review_courtlistener_docket_roots(source, reviewer=_Reviewer(_decision(date_result="unavailable")))
    )
    failure = rejected.roots[0].docket_lookup_review.failure_reason
    assert f"Use {expected} for date" in failure
    accepted = asyncio.run(
        review_courtlistener_docket_roots(source, reviewer=_Reviewer(_decision(date_result=expected)))
    )
    decision = accepted.roots[0].docket_lookup_review.decision
    assert decision.date.result.value == expected


def test_govinfo_fallback_reuses_saved_evidence_and_ignores_package_date():
    source = _source(client=_CourtListener(records=[_record()]))
    first = asyncio.run(review_courtlistener_docket_roots(source, reviewer=_Reviewer(_decision(None))))
    root_ids = docket_roots_for_govinfo(first)
    assert root_ids == (first.roots[0].id,)
    with pytest.raises(ValueError, match="GovInfo fallback retrieval decision"):
        asyncio.run(review_govinfo_docket_roots(first))
    saved = retrieve_govinfo_docket_evidence(
        first,
        root_ids=root_ids,
        client=_GovInfo(
            [
                {"packageId": "USCOURTS-mad-00-xx-0000", "title": "Unrelated case"},
                {
                    "packageId": "USCOURTS-mad-2_31-cv-45821",
                    "title": "Acme Company v. Reed",
                    "dateIssued": "2040-02-09",
                },
            ]
        ),
    )
    reviewer = _Reviewer(_decision(1))
    fallback = asyncio.run(review_govinfo_docket_roots(saved, reviewer=reviewer))
    (candidate,) = reviewer.contexts[0].candidates
    assert candidate.candidate_index == 1
    assert candidate.date_value == "31"
    assert candidate.date_kind == "filing_year_hint"
    assert fallback.roots[0].govinfo_docket_review.decision.date.result is MatchResult.MATCH
    judged = judge_docket_root_identities(fallback)
    assert judged.roots[0].identity_judgments[-1].verdict is IdentityVerdict.CORRECT_IDENTITY
    assert judged.get_substage(first.substage_runs[-1]) == first


@pytest.mark.parametrize(
    ("client", "skip"),
    [
        (_CourtListener(), DocketReviewSkip.NO_CANDIDATES),
        (
            _CourtListener(
                failure=CourtListenerError(
                    "Quota",
                    failure_type="upstream_rate_limit",
                    upstream_status_code=429,
                    upstream_detail={"retry_after_seconds": 3600},
                )
            ),
            DocketReviewSkip.INCOMPLETE_SEARCH,
        ),
    ],
)
def test_empty_and_incomplete_searches_remain_distinct_without_a_model(client, skip):
    source = _source(client=client)
    first = asyncio.run(review_courtlistener_docket_roots(source))
    assert first.roots[0].docket_lookup_review.skip is skip
    assert docket_roots_for_govinfo(first) == (first.roots[0].id,)
    fallback = retrieve_govinfo_docket_evidence(first, root_ids=(), client=_GovInfo(()))
    judged = judge_docket_root_identities(asyncio.run(review_govinfo_docket_roots(fallback)))
    assert judged.roots[0].identity_judgments == ()


def test_grounded_corrections_preserve_spans_and_bad_replacements_do_not_change_readings():
    source = _source(
        "Acme  Company v. Reed, Case No. 2:31-cv-45821 (D. Mass. July 6, 2032). Also compare 7:31-cv-65900.",
        client=_CourtListener(records=[_record()]),
    )
    assert len(source.roots) == 1
    original = source.roots[0]
    assert original.locator[-1].get_normalized().docket_number == "2:31-cv-45821"
    accepted = asyncio.run(
        review_courtlistener_docket_roots(
            source,
            reviewer=_Reviewer(_decision(name_quote="Acme Company v. Reed", number_quote="31-cv-45821")),
        )
    )
    assert accepted.roots[0].docket_lookup_review.decision is not None
    assert accepted.roots[0].case_name[-1].quote == "Acme  Company v. Reed"
    assert accepted.roots[0].locator[-1].get_normalized().docket_number == "31-cv-45821"
    assert accepted.roots[0].locator_span == original.locator_span
    for decision in (_decision(number_quote="7:31-cv-65900"), _decision(plaintiff="Invented Name")):
        rejected = asyncio.run(review_courtlistener_docket_roots(source, reviewer=_Reviewer(decision)))
        assert rejected.roots[0].docket_lookup_review.failure_reason
        assert rejected.roots[0].locator == original.locator
        assert rejected.roots[0].case_name == original.case_name


def test_missing_critical_field_produces_undetermined_identity():
    source = _source(client=_CourtListener(records=[_record(case_name=None)]))
    result = asyncio.run(
        review_courtlistener_docket_roots(source, reviewer=_Reviewer(_decision(name_result="unavailable")))
    )
    assert docket_roots_for_govinfo(result) == ()
    judged = judge_docket_root_identities(asyncio.run(review_govinfo_docket_roots(result)))
    assert judged.roots[0].identity_judgments[-1].verdict is IdentityVerdict.UNDETERMINED


def test_mellea_requirement_checks_saved_index_and_retains_repair_reason(monkeypatch):
    from mellea_lrc import llm

    source = _source(client=_CourtListener(records=[_record()]))
    context = DocketReviewContext.from_document(source, source.roots[0], "courtlistener")
    outputs = [SimpleNamespace(value=_decision(index=index).model_dump_json()) for index in (42, 0)]

    async def fake_instruct(session, spec, *, strategy, model_options):
        assert spec.output_format is DocketReviewDecision
        assert strategy.loop_budget == 3
        assert json.loads(spec.user_variables["evidence"])["candidates"][0]["candidate_index"] == 0
        (requirement,) = spec.requirements
        validations = [
            requirement.validation_fn(SimpleNamespace(last_output=lambda output=output: output))
            for output in outputs
        ]
        assert [validation.as_bool() for validation in validations] == [False, True]
        return SimpleNamespace(
            success=True,
            result=outputs[-1],
            result_index=1,
            sample_generations=outputs,
            sample_validations=[[(requirement, validation)] for validation in validations],
        )

    monkeypatch.setattr(llm, "run_instruct_ivr", fake_instruct)
    outcome = asyncio.run(MelleaDocketReviewer(session=object())(context))
    assert outcome.decision.selected_candidate_index == 0
    assert "saved shortlist" in outcome.attempts[0].failures[0]
