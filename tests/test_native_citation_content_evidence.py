"""Check occurrence-level proposition grounding and content-evidence replay."""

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
from mellea_lrc.extraction import attribute_short_citations, discover_short_citations
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.citation_content import (
    CONTENT_EVIDENCE,
    PROPOSITION_READING,
    ContentEvidenceOutcome,
    PropositionDecision,
)
from mellea_lrc.model.citations.reporter_page_resolution import RESOLVE_REPORTER_PAGES
from mellea_lrc.model.citations.review import ReviewAttempt
from mellea_lrc.model.preprocessed_document import TableOfAuthoritiesComponent
from mellea_lrc.workflows import (
    grow_roots,
    index_reporter_root_opinion_pages,
    resolve_reporter_citation_pages,
    retrieve_reporter_root_evidence,
    retrieve_reporter_root_opinions,
)
from mellea_lrc.workflows.judge_reporter_roots_rule import judge_reporter_roots_rule
from mellea_lrc.workflows.prepare_citation_evidence import prepare_citation_evidence
from mellea_lrc.workflows.read_reporter_citation_propositions import MelleaPropositionReviewer

_PROPOSITION = "The earlier court preserved\n the exception."
_CITATION = "Alpha v. Beta, 550 U.S. 544, 546 (2007)."
_SOURCE = f"{_PROPOSITION} {_CITATION}"
_SECRET_OPINION_TEXT = "The opinion's source text is only needed by downstream review."


class _OpinionClient:
    def __init__(self, pages):
        self.pages = pages

    def lookup_citation(self, volume, reporter, page):
        cluster = CourtListenerOpinionCluster(
            cluster_id="1",
            case_name="Alpha v. Beta",
            date_filed="2007",
            court_id="scotus",
            citations=(CourtListenerOpinionClusterCitation(volume, reporter, page),),
            sub_opinion_ids=tuple(self.pages),
        )
        return CourtListenerCitationLookup(f"{volume} {reporter} {page}", 200, (cluster,))

    def get_opinion(self, identifier):
        label = self.pages[identifier]
        return CourtListenerOpinion(
            opinion_id=identifier,
            cluster_id="1",
            opinion_type="lead" if identifier == "20" else "dissent",
            html_with_citations=(
                f'<page-number label="{label}" volume="550" edition="U.S.">{label}</page-number>'
                f"{_SECRET_OPINION_TEXT}"
            ),
        )


def _indexed(text=_SOURCE, *, pages=None, index_spans=()):
    document = Document.from_preprocessed(
        PreprocessedDocument(
            text=text,
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
            index_spans=index_spans,
        )
    )
    client = _OpinionClient({"20": "546", "21": "547"} if pages is None else pages)
    rooted = grow_roots(document)
    judged = judge_reporter_roots_rule(retrieve_reporter_root_evidence(rooted, client=client))
    attributed = attribute_short_citations(discover_short_citations(judged))
    return index_reporter_root_opinion_pages(retrieve_reporter_root_opinions(attributed, client=client))


def _prepare(document, reviewer, *, checkpoint=None):
    return asyncio.run(
        prepare_citation_evidence(document, proposition_reviewer=reviewer, checkpoint=checkpoint)
    )


async def _reader(_context):
    return PropositionDecision(
        quotes=("The earlier court preserved the exception.",), reason="The filing's stated use."
    )


async def _unexpected_review(_context):
    pytest.fail("This checkpoint does not require a proposition review")


def test_prepared_evidence_is_bound_to_own_occurrence_and_checkpoints(monkeypatch):
    indexed = _indexed(f"{_SOURCE} It also addressed statutory notice. Alpha, 550 U.S. at 547.")
    checkpoints = []
    requests = []

    async def run_review(session, spec, output_type, *, validate, review_key, **kwargs):
        requests.append(review_key)
        assert _SECRET_OPINION_TEXT not in str(spec.user_variables)
        assert "Ground every proposition" in kwargs["validation_description"]
        assert output_type is PropositionDecision
        quote = (
            "The earlier court preserved the exception."
            if len(requests) == 1
            else "It also addressed statutory notice."
        )
        decision = PropositionDecision(
            quotes=(quote,), reason="The filing attributes this use to the citation."
        )
        validate(decision)
        return decision, None, (ReviewAttempt(output=decision.model_dump_json()),)

    monkeypatch.setattr("mellea_lrc.llm.identity_review.run_identity_review", run_review)
    reviewer = MelleaPropositionReviewer(session=SimpleNamespace())
    final = _prepare(indexed, reviewer, checkpoint=checkpoints.append)
    root, leaf = final.citations
    assert requests == [(PROPOSITION_READING, root.id), (PROPOSITION_READING, leaf.id)]
    for citation, quote, opinion_id in (
        (root, _PROPOSITION, "20"),
        (leaf, "It also addressed statutory notice.", "21"),
    ):
        (proposition,) = citation.reporter_propositions
        (passage,) = proposition.passages
        assert final.text[passage.span.start : passage.span.end] == passage.quote == quote
        (evidence,) = citation.reporter_content_evidence
        assert evidence.outcome is ContentEvidenceOutcome.READY
        assert evidence.root_id == root.id
        assert evidence.pages[0].opinion_id == opinion_id
        assert citation.reporter_page_resolutions[evidence.resolution_index].root_id == evidence.root_id
        assert citation.reporter_propositions[evidence.proposition_index] == proposition
    assert final == Document.model_validate_json(final.model_dump_json())
    assert [item.substage_runs[-1] for item in checkpoints] == [
        RESOLVE_REPORTER_PAGES,
        PROPOSITION_READING,
        CONTENT_EVIDENCE,
    ]
    assert final.get_substage(RESOLVE_REPORTER_PAGES) == checkpoints[0]
    assert final.get_substage(PROPOSITION_READING) == checkpoints[1]
    assert _prepare(checkpoints[1], _unexpected_review) == final
    assert _prepare(final, _unexpected_review) == final


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        ({"20": "546", "21": "546"}, ContentEvidenceOutcome.AMBIGUOUS_PAGES),
        ({"20": "547"}, ContentEvidenceOutcome.MISSING_PAGES),
    ],
)
def test_unselected_pages_keep_the_filing_proposition_and_original_candidates(pages, expected):
    (root,) = _prepare(_indexed(pages=pages), _reader).roots
    (evidence,) = root.reporter_content_evidence
    assert evidence.outcome is expected
    assert not evidence.pages
    assert root.reporter_propositions[0].passages[0].quote == _PROPOSITION
    assert len(root.reporter_page_resolutions[0].pages[0].candidates) == (
        2 if expected is ContentEvidenceOutcome.AMBIGUOUS_PAGES else 0
    )


@pytest.mark.parametrize("toa", [False, True])
def test_missing_pinpoints_and_toa_entries_do_not_call_the_model(toa):
    citation = _CITATION if toa else _CITATION.replace(", 546", "")
    file = f"{_PROPOSITION} {citation}"
    index_spans = (TableOfAuthoritiesComponent(0, len(file)),) if toa else ()
    (root,) = _prepare(_indexed(file, index_spans=index_spans), _unexpected_review).roots
    assert root.reporter_content_evidence[0].outcome is (
        ContentEvidenceOutcome.NO_PROPOSITION if toa else ContentEvidenceOutcome.NO_PINCITE
    )
    if toa:
        assert root.reporter_propositions[0].decision.quotes == ()
    else:
        assert not root.reporter_propositions


@pytest.mark.parametrize("quote", ["550 U.S. 544", "A proposition that does not appear in the filing."])
def test_unbound_model_proposition_remains_a_failed_reading(quote):
    async def review(_context):
        return PropositionDecision(quotes=(quote,), reason="Attribution")

    (root,) = _prepare(_indexed(), review).roots
    assert root.reporter_content_evidence[0].outcome is ContentEvidenceOutcome.READING_FAILED
    assert not root.reporter_propositions[0].passages
    assert "Copy each proposition" in root.reporter_propositions[0].failure_reason


def test_reloaded_evidence_rejects_fabricated_page_or_proposition_text():
    saved = _prepare(_indexed(), _reader)
    payload = saved.model_dump(mode="json")
    (citation,) = payload["citations"]
    citation["reporter_content_evidence"][0]["pages"][0]["opinion_id"] = "99"
    with pytest.raises(ValidationError, match="saved proposition and page candidates"):
        Document.model_validate(payload)
    citation["reporter_content_evidence"][0]["pages"][0]["opinion_id"] = "20"
    proposal = citation["reporter_propositions"][0]
    altered = proposal["passages"][0]["quote"].replace("exception", "rule here")
    proposal["decision"]["quotes"] = [altered]
    proposal["passages"][0]["quote"] = altered
    with pytest.raises(ValidationError, match="differs from its filing source span"):
        Document.model_validate(payload)


@pytest.mark.parametrize("prepared", [False, True])
def test_changed_pinpoint_requires_rewinding_before_reading_or_reusing_evidence(prepared):
    resolved = resolve_reporter_citation_pages(_indexed())
    if prepared:
        resolved = _prepare(resolved, _reader)
    substage = "testing_change_pinpoint"
    (root,) = resolved.roots
    changed = resolved.replace_citation(root.record(substage).with_pin_cite_not_stated()).complete_substage(
        substage
    )
    with pytest.raises(ValueError, match="Rewind before page resolution"):
        _prepare(changed, _unexpected_review)
