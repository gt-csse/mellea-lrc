"""Review prepared citation content and derive a separate pinpoint assessment."""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Protocol

from mellea_lrc.model.citations import CitationVariant
from mellea_lrc.model.citations.citation_content import CONTENT_EVIDENCE
from mellea_lrc.model.citations.reporter_content_review import (
    JUDGE_CITATION_CONTENT,
    REVIEW_CITED_PAGES,
    REVIEW_FULL_OPINIONS,
    REVIEWABLE_EVIDENCE,
    SKIP_CONTENT_JUDGMENT,
    CitationPageAssessment,
    OpinionReviewScope,
    OpinionSupportResult,
    ReporterCitationContentJudgment,
    ReporterCitationSupportReview,
    ReporterSupportDecision,
    ReporterSupportResult,
    select_support_review,
    support_verdict,
)
from mellea_lrc.model.citations.reporter_opinion_review import SELECT_REPORTER_OPINIONS
from mellea_lrc.model.document import Document
from mellea_lrc.model.reporter_content_sources import (
    ReporterContentSources,
    current_selection_index,
    reporter_content_sources,
)
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.resolve_reporter_citation_pages import require_current_reporter_page_resolutions

_RUNS = (REVIEW_CITED_PAGES, REVIEW_FULL_OPINIONS, JUDGE_CITATION_CONTENT)


@dataclass(frozen=True, slots=True)
class ContentReviewContext:
    citation_id: str
    citation: str
    filing_excerpt: str
    propositions: tuple[str, ...]
    sources: ReporterContentSources


class ContentReviewer(Protocol):
    def __call__(
        self, context: ContentReviewContext
    ) -> Awaitable[ReporterSupportDecision | ReporterSupportResult]: ...


async def review_citation_content(
    document: Document, *, reviewer: ContentReviewer | None = None, checkpoint: Checkpoint | None = None
) -> Document:
    """Resume cited-page review, full-opinion fallback, and content judgment."""
    runs = tuple(name for name in document.substage_runs if name in _RUNS)
    if (
        CONTENT_EVIDENCE not in document.substage_runs
        or runs != _RUNS[: len(runs)]
        or document._pending_substages()
    ):
        raise ValueError("Review content from its completed, ordered evidence checkpoint")
    require_current_reporter_page_resolutions(document)
    if (
        runs
        and SELECT_REPORTER_OPINIONS in document.substage_runs
        and document.substage_runs.index(SELECT_REPORTER_OPINIONS) > document.substage_runs.index(runs[0])
    ):
        raise ValueError("Rewind before content review to apply changed opinion selections")
    for citation in document.citations:
        if any(
            review.selection_index != current_selection_index(citation, review.evidence_index)
            for review in citation.reporter_support_reviews
        ):
            raise ValueError("Rewind before content review to apply changed opinion selections")
    for scope in OpinionReviewScope:
        if scope.substage not in runs:
            document = await _review_scope(document, scope, reviewer)
            if checkpoint is not None:
                checkpoint(document)
    if JUDGE_CITATION_CONTENT not in runs:
        document = _judge_content(document)
        if checkpoint is not None:
            checkpoint(document)
    return document


async def _review_scope(
    document: Document, scope: OpinionReviewScope, reviewer: ContentReviewer | None
) -> Document:
    by_id = {citation.id: citation for citation in document.citations}
    occurrences = [
        citation
        for citation in document.citations
        if citation.reporter_content_evidence
        and citation.reporter_content_evidence[-1].outcome in REVIEWABLE_EVIDENCE
    ]
    if scope is OpinionReviewScope.FULL_OPINION:
        # Keep the same original opinion source prefix adjacent for cached providers.
        occurrences.sort(key=lambda citation: citation.reporter_content_evidence[-1].root_id)

    for citation in occurrences:
        evidence_index = len(citation.reporter_content_evidence) - 1
        if scope is OpinionReviewScope.FULL_OPINION and _settled_at_target(citation, evidence_index):
            continue
        evidence = citation.reporter_content_evidence[evidence_index]
        selection_index = current_selection_index(citation, evidence_index)
        sources = reporter_content_sources(by_id, citation, evidence_index, scope, selection_index)
        if not sources.excerpts:
            if scope is OpinionReviewScope.CITED_PAGES:
                continue
            result = ReporterSupportResult(
                failure_reason="The saved reporter opinions supply no reviewable text."
            )
        else:
            if reviewer is None:
                from mellea_lrc.workflows.reporter_content_mellea import MelleaContentReviewer

                reviewer = MelleaContentReviewer()
            assert evidence.proposition_index is not None
            proposition = citation.reporter_propositions[evidence.proposition_index]
            span, window = citation.site_span, proposition.source_window
            context = ContentReviewContext(
                citation_id=citation.id,
                citation=document.text[span.start : span.end],
                filing_excerpt=document.text[window.start : window.end],
                propositions=tuple(item.quote for item in proposition.passages),
                sources=sources,
            )
            response = await reviewer(context)
            result = (
                response
                if isinstance(response, ReporterSupportResult)
                else ReporterSupportResult(decision=response)
            )
        passages = ()
        if result.decision is not None:
            try:
                passages = sources.ground(result.decision)
            except ValueError as error:
                result = ReporterSupportResult(failure_reason=str(error), attempts=result.attempts)
        recorded = citation.record(scope.substage)
        review = ReporterCitationSupportReview(
            node_id=recorded.nodes[-1].id,
            evidence_index=evidence_index,
            selection_index=selection_index,
            scope=scope,
            passages=passages,
            page_assessment=sources.assess(passages)
            if result.decision is not None
            else CitationPageAssessment(),
            **result.model_dump(),
        )
        document = document.replace_citation(recorded.with_reporter_support_review(review))
    return document.complete_substage(scope.substage)


def _settled_at_target(citation: CitationVariant, evidence_index: int) -> bool:
    return any(
        review.evidence_index == evidence_index
        and review.scope is OpinionReviewScope.CITED_PAGES
        and review.decision is not None
        and review.decision.result is OpinionSupportResult.SUPPORTED
        and review.page_assessment.correct_page is True
        for review in citation.reporter_support_reviews
    )


def _judge_content(document: Document) -> Document:
    by_id = {citation.id: citation for citation in document.citations}
    for citation in document.citations:
        if not citation.reporter_content_evidence:
            continue
        evidence_index = len(citation.reporter_content_evidence) - 1
        evidence = citation.reporter_content_evidence[evidence_index]
        if evidence.outcome in SKIP_CONTENT_JUDGMENT:
            continue
        index = select_support_review(citation.reporter_support_reviews, evidence_index)
        review = citation.reporter_support_reviews[index] if index is not None else None
        complete = (
            reporter_content_sources(
                by_id, citation, evidence_index, review.scope, review.selection_index
            ).complete
            if review is not None and review.scope is OpinionReviewScope.FULL_OPINION
            else False
        )
        reason = (
            review.decision.reason
            if review is not None and review.decision is not None
            else f"No accepted opinion support review is available for {evidence.outcome.value} evidence."
        )
        if review is not None and review.decision is not None:
            if review.decision.result is OpinionSupportResult.NOT_FOUND and not complete:
                reason += " The saved full-opinion source is incomplete."
            elif (
                review.scope is OpinionReviewScope.CITED_PAGES
                and review.decision.result is OpinionSupportResult.CONTRADICTED
            ):
                reason += " Full-opinion review is needed to settle this assessment."
        recorded = citation.record(JUDGE_CITATION_CONTENT)
        judgment = ReporterCitationContentJudgment(
            node_id=recorded.nodes[-1].id,
            evidence_index=evidence_index,
            review_index=index,
            verdict=support_verdict(review, complete),
            page_assessment=review.page_assessment if review is not None else CitationPageAssessment(),
            reason=reason,
        )
        document = document.replace_citation(recorded.with_reporter_content_judgment(judgment))
    return document.complete_substage(JUDGE_CITATION_CONTENT)
