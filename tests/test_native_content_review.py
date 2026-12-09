"""Review grounded cited pages and saved full opinions with offline collaborators."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mellea_lrc.courtlistener import (
    CourtListenerCitationLookup,
    CourtListenerOpinion,
    CourtListenerOpinionCluster,
    CourtListenerOpinionClusterCitation,
)
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.citation_content import PropositionDecision
from mellea_lrc.model.citations.reporter_content_review import (
    JUDGE_CITATION_CONTENT,
    REVIEW_CITED_PAGES,
    REVIEW_FULL_OPINIONS,
    OpinionEvidenceQuote,
    OpinionReviewScope,
    OpinionSupportResult,
    ReporterPinpointVerdict,
    ReporterSupportDecision,
    ReporterSupportResult,
)
from mellea_lrc.model.citations.reporter_opinion_review import ReporterCitationOpinionDecision
from mellea_lrc.model.citations.review import ReviewAttempt
from mellea_lrc.workflows import (
    grow_roots,
    index_reporter_root_opinion_pages,
    resolve_reporter_citation_pages,
    retrieve_reporter_root_evidence,
    retrieve_reporter_root_opinions,
)
from mellea_lrc.workflows.judge_reporter_roots_rule import judge_reporter_roots_rule
from mellea_lrc.workflows.prepare_citation_evidence import prepare_citation_evidence
from mellea_lrc.workflows.reporter_content_mellea import MelleaContentReviewer
from mellea_lrc.workflows.review_citation_content import review_citation_content
from mellea_lrc.workflows.select_reporter_citation_opinions import select_reporter_citation_opinions

_FILING = "The limitation applies after notice."
_CITATION = "Alpha v. Beta, 550 U.S. 544, 546 (2007)."
_AT_TARGET = "Notified parties are subject to the limitation."
_ELSEWHERE = "The limitation applies after required notice."


def _page(label, text):
    return f'<page-number label="{label}" volume="550" edition="U.S.">{label}</page-number><p>{text}</p>'


class _Client:
    def __init__(self, writings):
        self.writings = writings

    def lookup_citation(self, volume, reporter, page):
        cluster = CourtListenerOpinionCluster(
            cluster_id="1",
            case_name="Alpha v. Beta",
            date_filed="2007",
            court_id="scotus",
            citations=(CourtListenerOpinionClusterCitation(volume, reporter, page),),
            sub_opinion_ids=tuple(self.writings),
        )
        return CourtListenerCitationLookup(f"{volume} {reporter} {page}", 200, (cluster,))

    def get_opinion(self, identifier):
        text = self.writings[identifier]
        if text is None:
            return None
        return CourtListenerOpinion(
            opinion_id=identifier,
            cluster_id="1",
            opinion_type="lead" if identifier == "20" else "dissent",
            html_with_citations=text,
        )


async def _proposition(_context):
    return PropositionDecision(quotes=(_FILING,), reason="This is the attributed use.")


def _prepared(writings=None, *, citation=_CITATION, select=None):
    client = _Client({"20": _page(546, _AT_TARGET)} if writings is None else writings)
    document = Document.from_preprocessed(
        PreprocessedDocument(
            text=f"{_FILING} {_CITATION if citation is None else citation}",
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
        )
    )
    document = grow_roots(document)
    document = judge_reporter_roots_rule(retrieve_reporter_root_evidence(document, client=client))
    document = index_reporter_root_opinion_pages(retrieve_reporter_root_opinions(document, client=client))
    if select is not None:

        async def select_page(_context):
            return ReporterCitationOpinionDecision.model_validate(
                {"choices": [{"page_index": 0, "candidate_index": select}], "reason": "Selected writing."}
            )

        document = asyncio.run(
            select_reporter_citation_opinions(resolve_reporter_citation_pages(document), reviewer=select_page)
        )
    return asyncio.run(prepare_citation_evidence(document, proposition_reviewer=_proposition))


def _response(result, quote=None, *, opinion_id="20"):
    return ReporterSupportDecision(
        result=result,
        evidence=(OpinionEvidenceQuote(opinion_id=opinion_id, quote=quote),) if quote is not None else (),
        reason="Assessment of the filing's attribution.",
    )


def _review(document, reviewer, *, checkpoint=None):
    return asyncio.run(review_citation_content(document, reviewer=reviewer, checkpoint=checkpoint))


async def _unexpected_review(_context):
    pytest.fail("This checkpoint does not require a review")


def test_model_adapter_and_page_support_finish_at_the_written_pinpoint(monkeypatch):
    calls = []

    async def run_review(_session, spec, schema, *, validate, review_key, **_kwargs):
        calls.append(review_key)
        assert schema is ReporterSupportDecision
        assert _AT_TARGET in spec.prefix
        assert "546" in spec.user_variables["markers"]
        decision = _response(OpinionSupportResult.SUPPORTED, _AT_TARGET)
        validate(decision)
        return decision, None, (ReviewAttempt(output=decision.model_dump_json()),)

    monkeypatch.setattr("mellea_lrc.llm.identity_review.run_identity_review", run_review)
    prepared = _prepared()
    reviewed = _review(prepared, MelleaContentReviewer(session=SimpleNamespace()))
    (root,) = reviewed.roots
    assert calls == [(REVIEW_CITED_PAGES, root.id)]
    (review,) = root.reporter_support_reviews
    assert review.scope is OpinionReviewScope.CITED_PAGES
    found = review.passages[0]
    opinion = root.reporter_root_opinion_page_index.opinions[0]
    assert opinion.text[found.span.start : found.span.end] == _AT_TARGET
    judgment = root.reporter_content_judgments[0]
    assert judgment.verdict is ReporterPinpointVerdict.CORRECT_PINCITE
    assert judgment.page_assessment.correct_page is True
    assert judgment.page_assessment.found_pages[0].first == 546


def test_full_opinion_fallback_keeps_support_separate_from_location_and_replays():
    prepared = _prepared({"20": _page(546, "Background.") + _page(547, _ELSEWHERE)})
    contexts = []
    checkpoints = []

    async def reader(context):
        contexts.append(context)
        if context.sources.scope is OpinionReviewScope.CITED_PAGES:
            assert _ELSEWHERE not in context.sources.excerpts[0].text
            return _response(OpinionSupportResult.UNAVAILABLE)
        return _response(OpinionSupportResult.SUPPORTED, _ELSEWHERE)

    result = _review(prepared, reader, checkpoint=checkpoints.append)
    assert [item.sources.scope for item in contexts] == list(OpinionReviewScope)
    assert contexts[0].propositions == contexts[1].propositions == (_FILING,)
    judgment = result.roots[0].reporter_content_judgments[0]
    assert judgment.verdict is ReporterPinpointVerdict.CORRECT_PINCITE
    assert judgment.page_assessment.correct_page is False
    assert judgment.page_assessment.found_pages[0].first == 547
    assert [item.substage_runs[-1] for item in checkpoints] == [
        REVIEW_CITED_PAGES,
        REVIEW_FULL_OPINIONS,
        JUDGE_CITATION_CONTENT,
    ]
    assert result == Document.model_validate_json(result.model_dump_json())
    assert result.get_substage(REVIEW_CITED_PAGES) == checkpoints[0]
    assert _review(checkpoints[1], _unexpected_review) == result
    assert _review(result, _unexpected_review) == result


def test_cited_page_scope_uses_the_saved_ambiguous_opinion_selection():
    prepared = _prepared(
        {"20": _page(546, _AT_TARGET), "21": _page(546, "This is the selected writing.")}, select=1
    )
    scopes = []

    async def reader(context):
        scopes.append(context.sources.scope)
        assert [item.opinion_id for item in context.sources.excerpts] == ["21"]
        return _response(OpinionSupportResult.SUPPORTED, "This is the selected writing.", opinion_id="21")

    (root,) = _review(prepared, reader).roots
    assert scopes == [OpinionReviewScope.CITED_PAGES]
    assert root.reporter_support_reviews[0].selection_index == 0
    assert root.reporter_content_judgments[0].page_assessment.correct_page is True


@pytest.mark.parametrize("complete", [False, True])
def test_full_opinion_absence_requires_every_saved_writing(complete):
    prepared = _prepared({"20": _page(546, _AT_TARGET), "21": _page(548, "Dissent.") if complete else None})

    async def reader(context):
        if context.sources.scope is OpinionReviewScope.CITED_PAGES:
            return _response(OpinionSupportResult.CONTRADICTED, _AT_TARGET)
        assert context.sources.complete is complete
        return _response(OpinionSupportResult.NOT_FOUND)

    judgment = _review(prepared, reader).roots[0].reporter_content_judgments[0]
    assert judgment.verdict is (
        ReporterPinpointVerdict.WRONG_PINCITE if complete else ReporterPinpointVerdict.UNDETERMINED
    )


def test_unconfirmed_pagination_retains_affirmative_content_and_unknown_page():
    text = '<span class="star-pagination">*500</span>' + _AT_TARGET
    prepared = _prepared({"20": text}, citation=_CITATION.replace("546", "500"), select=0)

    async def reader(context):
        if context.sources.scope is OpinionReviewScope.CITED_PAGES:
            return _response(OpinionSupportResult.SUPPORTED, _AT_TARGET)
        return ReporterSupportResult(failure_reason="The expanded review did not produce a response.")

    (root,) = _review(prepared, reader).roots
    assert len(root.reporter_support_reviews) == 2
    assert root.reporter_content_judgments[0].verdict is ReporterPinpointVerdict.CORRECT_PINCITE
    assert root.reporter_content_judgments[0].page_assessment.correct_page is None


def test_grounding_and_page_scope_failures_cannot_produce_a_negative_verdict():
    async def reader(context):
        if context.sources.scope is OpinionReviewScope.CITED_PAGES:
            return _response(OpinionSupportResult.NOT_FOUND)
        return _response(OpinionSupportResult.CONTRADICTED, "That quote never appeared.")

    (root,) = _review(_prepared(), reader).roots
    page, full = root.reporter_support_reviews
    assert "cannot establish absence" in page.failure_reason
    assert "contiguous supplied excerpt" in full.failure_reason
    assert root.reporter_content_judgments[0].verdict is ReporterPinpointVerdict.UNDETERMINED


def test_reload_rejects_changed_opinion_spans_and_page_assessment():
    async def reader(_context):
        return _response(OpinionSupportResult.SUPPORTED, _AT_TARGET)

    payload = _review(_prepared(), reader).model_dump(mode="json")
    review = payload["citations"][0]["reporter_support_reviews"][0]
    span = review["passages"][0]["span"]
    span["start"] += 1
    span["end"] += 1
    with pytest.raises(ValidationError, match="differs from its reviewed source span"):
        Document.model_validate(payload)
    span["start"] -= 1
    span["end"] -= 1
    review["page_assessment"]["correct_page"] = False
    with pytest.raises(ValidationError, match="must follow the saved opinion markers"):
        Document.model_validate(payload)


def test_no_pinpoint_skips_content_review():
    prepared = _prepared(citation=_CITATION.replace(", 546", ""))
    (root,) = _review(prepared, _unexpected_review).roots
    assert root.reporter_support_reviews == root.reporter_content_judgments == ()
