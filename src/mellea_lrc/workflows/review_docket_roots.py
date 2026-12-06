"""Review native docket roots using saved CourtListener and GovInfo evidence."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Protocol

from mellea_lrc.model.citations.docket_review import (
    COURTLISTENER_REVIEW,
    GOVINFO_REVIEW,
    DocketModelReview,
    DocketReviewDecision,
    DocketReviewResult,
    DocketReviewSkip,
)
from mellea_lrc.model.citations.full_docket import FullDocketCitation
from mellea_lrc.model.citations.judgments import IdentityVerdict, MatchResult
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.docket_review_context import DocketReviewContext, DocketReviewProvider
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.identity_review_readings import apply_review_readings
from mellea_lrc.workflows.retrieve_docket_root_evidence import SUBSTAGE as COURTLISTENER_EVIDENCE
from mellea_lrc.workflows.retrieve_govinfo_docket_evidence import SUBSTAGE as GOVINFO_EVIDENCE

IDENTITY_JUDGMENT = "validate_roots_citation_identity.lookup_docket_roots.judge_identity_from_fields"


class DocketReviewer(Protocol):
    def __call__(
        self, context: DocketReviewContext
    ) -> Awaitable[DocketReviewDecision | DocketReviewResult]: ...


async def review_courtlistener_docket_roots(
    document: Document, *, reviewer: DocketReviewer | None = None, checkpoint: Checkpoint | None = None
) -> Document:
    """Reread and compare docket roots against their saved CourtListener evidence."""
    if COURTLISTENER_EVIDENCE not in document.substage_runs or document._pending_substages():
        raise ValueError("Complete CourtListener docket retrieval before review")
    return await _review_docket_roots(document, "courtlistener", COURTLISTENER_REVIEW, reviewer, checkpoint)


def docket_roots_for_govinfo(document: Document) -> tuple[str, ...]:
    """Return docket roots without a selected CourtListener record."""
    if COURTLISTENER_REVIEW not in document.substage_runs:
        raise ValueError("Complete CourtListener docket review before choosing GovInfo fallback roots")
    selected = []
    for root in document.roots:
        if isinstance(root, FullDocketCitation):
            if root.docket_lookup_review is None:
                raise ValueError("Docket root is missing its saved CourtListener review")
            if _selection(root.docket_lookup_review) is None:
                selected.append(root.id)
    return tuple(selected)


async def review_govinfo_docket_roots(
    document: Document, *, reviewer: DocketReviewer | None = None, checkpoint: Checkpoint | None = None
) -> Document:
    """Review explicitly retrieved GovInfo evidence for the fallback roots."""
    fallback = docket_roots_for_govinfo(document)
    if (fallback and GOVINFO_EVIDENCE not in document.substage_runs) or document._pending_substages():
        raise ValueError("Complete the GovInfo fallback retrieval decision before review")
    return await _review_docket_roots(document, "govinfo", GOVINFO_REVIEW, reviewer, checkpoint)


def judge_docket_root_identities(document: Document, *, checkpoint: Checkpoint | None = None) -> Document:
    """Derive identity from a selected record's four validated field comparisons."""
    runs = document.substage_runs
    if (
        COURTLISTENER_REVIEW not in runs
        or GOVINFO_REVIEW not in runs
        or runs.index(COURTLISTENER_REVIEW) >= runs.index(GOVINFO_REVIEW)
        or document._pending_substages()
    ):
        raise ValueError("Complete the ordered docket reviews before judging docket identities")
    if IDENTITY_JUDGMENT in runs:
        return document
    for root in document.roots:
        if not isinstance(root, FullDocketCitation):
            continue
        decision = _selection(root.docket_lookup_review) or _selection(root.govinfo_docket_review)
        if decision is not None:
            fields = (decision.docket_number, decision.case_name, decision.court, decision.date)
            if any(field.result is MatchResult.MISMATCH for field in fields):
                verdict = IdentityVerdict.WRONG_IDENTITY
            elif any(field.result is MatchResult.UNAVAILABLE for field in fields[:2]):
                verdict = IdentityVerdict.UNDETERMINED
            else:
                verdict = IdentityVerdict.CORRECT_IDENTITY
            document = document.replace_citation(
                root.record(IDENTITY_JUDGMENT).with_identity_judgment(verdict)
            )
    document = document.complete_substage(IDENTITY_JUDGMENT)
    if checkpoint is not None:
        checkpoint(document)
    return document


def _selection(review: DocketModelReview | None) -> DocketReviewDecision | None:
    decision = review.decision if review is not None else None
    return decision if decision is not None and decision.selected_candidate_index is not None else None


async def _review_docket_roots(
    document: Document,
    provider: DocketReviewProvider,
    substage: str,
    reviewer: DocketReviewer | None,
    checkpoint: Checkpoint | None,
) -> Document:
    if substage in document.substage_runs:
        return document
    for root in document.roots:
        if not isinstance(root, FullDocketCitation):
            continue
        lookup = root.docket_lookup if provider == "courtlistener" else root.govinfo_docket_lookup
        if provider == "govinfo" and (lookup is None or _selection(root.docket_lookup_review) is not None):
            continue
        if lookup is None:
            raise ValueError("A docket root is missing its saved CourtListener lookup")
        citation = root.record(substage)
        incomplete = lookup.failure is not None or any(attempt.failure for attempt in lookup.attempts)
        if not lookup.shortlisted_candidate_indices:
            skip = DocketReviewSkip.INCOMPLETE_SEARCH if incomplete else DocketReviewSkip.NO_CANDIDATES
            result = DocketReviewResult(skip=skip)
        else:
            context = DocketReviewContext.from_document(document, root, provider)
            if reviewer is None:
                from mellea_lrc.workflows.docket_mellea import MelleaDocketReviewer

                reviewer = MelleaDocketReviewer()
            response = await reviewer(context)
            result = (
                response
                if isinstance(response, DocketReviewResult)
                else DocketReviewResult(decision=response)
            )
            citation, result = _apply_review(document.text, citation, context, result)
        saved = DocketModelReview(node_id=citation.nodes[-1].id, **result.model_dump(mode="python"))
        document = document.replace_citation(citation.with_docket_review(saved))
    document = document.complete_substage(substage)
    if checkpoint is not None:
        checkpoint(document)
    return document


def _apply_review(
    source: str, citation: FullDocketCitation, context: DocketReviewContext, result: DocketReviewResult
) -> tuple[FullDocketCitation, DocketReviewResult]:
    decision = result.decision
    if decision is None:
        return citation, result
    try:
        corrections = context.validate_decision(decision)
    except ValueError as exc:
        return citation, DocketReviewResult(failure_reason=str(exc), attempts=result.attempts)
    if (number_span := corrections.get("docket_number")) is not None and number_span != citation.locator[
        -1
    ].number_span:
        citation = citation.with_docket_number(source, number_span)
    return apply_review_readings(
        source, citation, corrections, case_name=decision.case_name, court=decision.court, date=decision.date
    ), result
