"""Validate review lineage and source spans when loading native content history."""

from mellea_lrc.model.citations import CitationVariant
from mellea_lrc.model.citations.reporter_content_review import (
    JUDGE_CITATION_CONTENT,
    REVIEWABLE_EVIDENCE,
    SKIP_CONTENT_JUDGMENT,
    CitationPageAssessment,
    OpinionReviewScope,
    select_support_review,
    support_verdict,
)
from mellea_lrc.model.reporter_content_sources import reporter_content_sources


def validate_reporter_content_reviews(citations: tuple[CitationVariant, ...]) -> None:
    reviewed = tuple(c for c in citations if c.reporter_support_reviews or c.reporter_content_judgments)
    if not reviewed:
        return
    by_id = {citation.id: citation for citation in citations}
    for citation in reviewed:
        _validate_reviews(by_id, citation)
        _validate_judgments(by_id, citation)


def _validate_reviews(by_id: dict[str, CitationVariant], citation: CitationVariant) -> None:
    nodes = {node.id: (i, node.substage) for i, node in enumerate(citation.nodes)}
    reviewed = set()
    for review in citation.reporter_support_reviews:
        position, substage = nodes[review.node_id]
        key = review.evidence_index, review.scope
        if substage != review.scope.substage or key in reviewed:
            raise ValueError("Each content review scope needs one correctly named decision node")
        reviewed.add(key)
        if not 0 <= review.evidence_index < len(citation.reporter_content_evidence):
            raise ValueError("Content review requires a saved evidence record")
        evidence = citation.reporter_content_evidence[review.evidence_index]
        if nodes[evidence.node_id][0] >= position or evidence.outcome not in REVIEWABLE_EVIDENCE:
            raise ValueError("Content review must follow prepared, reviewable evidence")
        selection_index = next(
            (
                i
                for i, selection in enumerate(citation.reporter_opinion_reviews)
                if selection.resolution_index == evidence.resolution_index
                and nodes[selection.node_id][0] < position
            ),
            None,
        )
        if review.selection_index != selection_index:
            raise ValueError("Content review must retain its exact earlier opinion selection")
        if review.decision is not None:
            sources = reporter_content_sources(
                by_id, citation, review.evidence_index, review.scope, selection_index
            )
            if not sources.excerpts:
                raise ValueError("An accepted content review requires supplied opinion text")
            sources.check_passages(review.decision, review.passages)
            if sources.assess(review.passages) != review.page_assessment:
                raise ValueError("A page assessment must follow the saved opinion markers")


def _validate_judgments(by_id: dict[str, CitationVariant], citation: CitationVariant) -> None:
    nodes = {node.id: (i, node.substage) for i, node in enumerate(citation.nodes)}
    judged = set()
    for judgment in citation.reporter_content_judgments:
        position, substage = nodes[judgment.node_id]
        if substage != JUDGE_CITATION_CONTENT or judgment.evidence_index in judged:
            raise ValueError("Each content judgment needs one correctly named decision node")
        judged.add(judgment.evidence_index)
        if judgment.evidence_index >= len(citation.reporter_content_evidence):
            raise ValueError("Content judgment requires saved evidence")
        evidence = citation.reporter_content_evidence[judgment.evidence_index]
        if nodes[evidence.node_id][0] >= position or evidence.outcome in SKIP_CONTENT_JUDGMENT:
            raise ValueError("Content judgment must follow eligible evidence")
        reviews = tuple(
            review for review in citation.reporter_support_reviews if nodes[review.node_id][0] < position
        )
        index = select_support_review(reviews, judgment.evidence_index)
        if judgment.review_index != index:
            raise ValueError("Content judgment must reference the appropriate earlier review")
        review = reviews[index] if index is not None else None
        complete = (
            reporter_content_sources(
                by_id, citation, judgment.evidence_index, review.scope, review.selection_index
            ).complete
            if review is not None and review.scope is OpinionReviewScope.FULL_OPINION
            else False
        )
        if judgment.verdict != support_verdict(review, complete) or judgment.page_assessment != (
            review.page_assessment if review else CitationPageAssessment()
        ):
            raise ValueError("Content judgment must follow the saved review and source availability")
