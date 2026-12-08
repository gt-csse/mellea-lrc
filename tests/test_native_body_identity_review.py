"""Exercise fallback identity evidence, grounding, and checkpoint replay offline."""

import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mellea_lrc.courtlistener import CourtListenerCitationLookup
from mellea_lrc.courtlistener.search import normalize_search_payload
from mellea_lrc.govinfo import GovInfoSearchPage
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.body_evidence import BODY_REVIEW, BodyCorroborationDecision, BodySource
from mellea_lrc.model.citations.judgments import IdentityBasis, IdentityVerdict
from mellea_lrc.model.citations.review import ReviewAttempt
from mellea_lrc.workflows import grow_roots
from mellea_lrc.workflows.body_review_mellea import MelleaBodyReviewer
from mellea_lrc.workflows.validate_root_identities import validate_root_identities

_CUTOFF = date(2025, 4, 18)
_LOCATOR = "2021 WL 3081160"
_CITATION = f"Acme v. Reed, {_LOCATOR} (D. Mass. 2021)"
_FUTURE = "The subsequent sanction discusses fabricated citations."
_METADATA = "Retained provider metadata"
_BODY = f"On this record the usual rule applies. See {_CITATION}."


class _CourtListener:
    def __init__(self, *, include_earlier=True, earlier_body=_BODY):
        self.include_earlier = include_earlier
        self.earlier_body = earlier_body
        self.calls = []

    def lookup_citation(self, volume, reporter, page):
        self.calls.append(("lookup", volume, reporter, page))
        return CourtListenerCitationLookup(citation=_LOCATOR, status=404, clusters=())

    def search(self, query, search_type, cursor=None):
        self.calls.append(("search", search_type, query, cursor))
        rows = []
        if search_type == "o":
            if self.include_earlier:
                rows.append({"id": 990, "dateFiled": "2024-01-01", "opinions": [{"id": 11}]})
            rows.append(
                {
                    "id": 991,
                    "dateFiled": "2026-03-31",
                    "opinions": [{"id": 12}],
                    "snippet": _FUTURE,
                }
            )
        return normalize_search_payload(
            {"count": len(rows), "results": rows, "provider_field": _METADATA},
            query=query,
            search_type=search_type,
            semantic=False,
        )

    def get_opinion_body_record(self, identifier):
        self.calls.append(("body", identifier))
        text = self.earlier_body if identifier == "11" else _FUTURE + f" {_LOCATOR}"
        return {"id": int(identifier), "plain_text": text}


class _GovInfo:
    def search(self, query, **kwargs):
        return GovInfoSearchPage({"count": 0, "results": []}, (), 0, None)


def _rooted(citation=_CITATION):
    return grow_roots(
        Document.from_preprocessed(
            PreprocessedDocument(
                text=f"The filing invokes another authority. {citation}.",
                source_metadata=SourceMetadata(path="filing.txt"),
                preprocessing_metadata=PreprocessingMetadata(),
            )
        )
    )


def _decision(**changes):
    filing = {
        "locator": _LOCATOR,
        "case_name": "Acme v. Reed",
        "court": "D. Mass.",
        "date": "2021",
    }
    return BodyCorroborationDecision.model_validate(
        {
            "source": "courtlistener_opinion",
            "evidence_index": 0,
            "citation_quote": _CITATION,
            "context_quote": "On this record the usual rule applies.",
            "treatment": "cites_as_authority",
            "filing": {
                **filing,
                "normalized_case_name": {"kind": "adversarial", "plaintiff": "Acme", "defendant": "Reed"},
            },
            "third_party": filing,
            "comparisons": {
                field: {"result": "match", "reason": "The printed readings agree"} for field in filing
            },
            "identity_verdict": "correct_identity",
            "reason": "The earlier independent opinion cites this case by the same locator.",
            **changes,
        }
    )


def _evaluate(document, client=None, *, reviewer=None, checkpoint=None, cutoff=_CUTOFF):
    return asyncio.run(
        validate_root_identities(
            document,
            retrospective_date=cutoff,
            courtlistener_client=client if client is not None else _CourtListener(),
            govinfo_client=_GovInfo(),
            body_reviewer=reviewer,
            checkpoint=checkpoint,
        )
    )


def test_end_to_end_preserves_cutoff_and_replays_body_review(monkeypatch):
    client = _CourtListener()
    checkpoints = []
    seen = []

    async def run_review(_session, spec, _schema, *, validate, review_key, **_kwargs):
        seen.append(review_key)
        assert _CITATION in spec.user_variables["evidence"]
        assert _FUTURE not in str(spec.user_variables)
        assert _METADATA not in str(spec.user_variables)
        decision = _decision()
        validate(decision)
        return decision, None, (ReviewAttempt(output=decision.model_dump_json()),)

    monkeypatch.setattr("mellea_lrc.llm.identity_review.run_identity_review", run_review)
    reviewer = MelleaBodyReviewer(session=SimpleNamespace())
    final = _evaluate(_rooted(), client, reviewer=reviewer, checkpoint=checkpoints.append)
    (root,) = final.roots
    assert seen == [(BODY_REVIEW, root.id)]
    assert root.identity_judgments[-1].verdict is IdentityVerdict.CORRECT_IDENTITY
    assert root.identity_judgments[-1].basis is IdentityBasis.THIRD_PARTY
    assert root.selected_reporter_cluster(root.identity_judgments[-1]) is None
    assert final == Document.model_validate_json(final.model_dump_json())
    assert final.get_substage(checkpoints[-2].substage_runs[-1]) == checkpoints[-2]
    review = root.body_review
    evidence = root.body_searches[0].evidence[review.decision.evidence_index]
    assert evidence.excerpt[review.quote_span.start : review.quote_span.end] == _CITATION
    assert _FUTURE in str(root.body_searches[0].attempts)
    assert [item.body_id for item in root.body_searches[0].evidence] == ["11"]
    calls = list(client.calls)
    assert _evaluate(final, client, reviewer=reviewer, checkpoint=checkpoints.append) == final
    assert _evaluate(checkpoints[-2], client, reviewer=reviewer) == final
    assert client.calls == calls
    with pytest.raises(ValueError, match="cutoff differs"):
        _evaluate(checkpoints[-2], client, cutoff=date(2026, 4, 18))
    assert client.calls == calls


def test_no_eligible_excerpt_skips_model_without_issuing_a_judgment():
    async def unexpected_review(_context):
        pytest.fail("Future search pages must not be sent to a reviewer")

    final = _evaluate(_rooted(), _CourtListener(include_earlier=False), reviewer=unexpected_review)
    (root,) = final.roots
    assert root.body_review.skipped == "no_eligible_evidence"
    assert root.body_review.attempts == ()
    assert not root.identity_judgments


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"source": BodySource.GOVINFO_OPINION}, "index from the supplied source"),
        ({"citation_quote": "Acme v. Reed"}, "including the locator anchor"),
        (
            {
                "treatment": "explicitly_disputes",
                "identity_verdict": "wrong_identity",
                "context_quote": "Acme v. Reed",
            },
            "surrounding discussion",
        ),
        (
            {
                "third_party": {
                    "locator": _LOCATOR,
                    "case_name": "Another v. Case",
                    "court": "D. Mass.",
                    "date": "2021",
                }
            },
            "Copy the third-party case_name",
        ),
    ],
)
def test_invalid_reviewer_output_leaves_no_verdict_or_corrections(changes, message):
    async def review(_context):
        return _decision(**changes)

    final = _evaluate(_rooted(), reviewer=review)
    (root,) = final.roots
    assert message in root.body_review.failure_reason
    assert not root.identity_judgments
    assert root.case_name == final.get_substage(final.substage_runs[-2]).roots[0].case_name


def test_reload_rejects_changed_evidence_pointer_or_verdict():
    async def review(_context):
        return _decision()

    payload = _evaluate(_rooted(), reviewer=review).model_dump(mode="json")
    (root,) = payload["citations"]
    root["body_review"]["decision"]["evidence_index"] = 10
    with pytest.raises(ValidationError, match="valid evidence index"):
        Document.model_validate(payload)
    root["body_review"]["decision"]["evidence_index"] = 0
    root["identity_judgments"][-1]["basis"] = None
    with pytest.raises(ValidationError, match="must match its saved review"):
        Document.model_validate(payload)


def test_docket_body_support_without_the_decision_date_is_qualified():
    docket = "2:21-cv-30811"
    occurrence = f"Acme v. Reed, Case No. {docket}"
    client = _CourtListener(earlier_body=f"On this record the rule applies. See {occurrence}.")
    rooted = _rooted(f"{occurrence} (D. Mass. 2021)")

    def decision(verdict):
        payload = _decision().model_dump(mode="json")
        return BodyCorroborationDecision.model_validate(
            {
                **payload,
                "citation_quote": occurrence,
                "context_quote": None,
                "filing": {**payload["filing"], "locator": docket},
                "third_party": {"locator": docket, "case_name": "Acme v. Reed", "court": None, "date": None},
                "comparisons": {
                    **payload["comparisons"],
                    "court": {"result": "unavailable", "reason": "No court in the earlier citation"},
                    "date": {"result": "unavailable", "reason": "No date in the earlier citation"},
                },
                "identity_verdict": verdict,
            }
        )

    async def unqualified(_context):
        return decision("correct_identity")

    final = _evaluate(rooted, client, reviewer=unqualified)
    assert "requires the cited decision date" in final.roots[0].body_review.failure_reason
    assert not final.roots[0].identity_judgments

    async def qualified(_context):
        return decision("partially_corroborated")

    saved = final.get_substage(final.substage_runs[-2])
    calls = list(client.calls)
    final = _evaluate(saved, client, reviewer=qualified)
    assert final.roots[0].identity_judgments[-1].verdict is IdentityVerdict.PARTIALLY_CORROBORATED
    assert client.calls == calls
