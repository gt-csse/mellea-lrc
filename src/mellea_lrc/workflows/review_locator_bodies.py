"""Review saved third-party citations for identity without further retrieval."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Protocol

from mellea_lrc.model.citations import FullCitationVariant, FullDocketCitation
from mellea_lrc.model.citations.body_evidence import (
    BODY_REVIEW,
    BODY_SUBSTAGES,
    BodyCorroborationDecision,
    BodyCorroborationResult,
    BodyCorroborationReview,
)
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.judgments import IdentityVerdict
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.body_review_context import BodyReviewContext, GroundedBodyReview
from mellea_lrc.workflows.grow_roots import Checkpoint

_OPEN = {IdentityVerdict.UNDETERMINED, IdentityVerdict.PARTIALLY_CORROBORATED}


class BodyReviewer(Protocol):
    def __call__(
        self, context: BodyReviewContext
    ) -> Awaitable[BodyCorroborationDecision | BodyCorroborationResult]: ...


async def review_locator_bodies(
    document: Document,
    *,
    reviewer: BodyReviewer | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Issue one review per open root using only its saved locator excerpts."""
    searches = tuple(name for name in document.substage_runs if name in BODY_SUBSTAGES.values())
    if searches != tuple(BODY_SUBSTAGES.values()) or document._pending_substages():
        raise ValueError("Complete the ordered locator body searches before review")
    if BODY_REVIEW in document.substage_runs:
        return document
    for root in document.roots:
        if root.identity_judgments and root.identity_judgments[-1].verdict not in _OPEN:
            continue
        if {item.source for item in root.body_searches} != set(BODY_SUBSTAGES):
            raise ValueError("Each open root needs the saved searches from all body providers")
        recorded = root.record(BODY_REVIEW)
        context = BodyReviewContext.from_document(document, root)
        if not context.evidence:
            result = BodyCorroborationResult(skipped="no_eligible_evidence")
            saved = BodyCorroborationReview(node_id=recorded.nodes[-1].id, **result.model_dump())
        else:
            if reviewer is None:
                from mellea_lrc.workflows.body_review_mellea import MelleaBodyReviewer

                reviewer = MelleaBodyReviewer()
            response = await reviewer(context)
            result = (
                response
                if isinstance(response, BodyCorroborationResult)
                else BodyCorroborationResult(decision=response)
            )
            recorded, saved = _validate_and_apply(document.text, recorded, context, result)
        document = document.replace_citation(recorded.with_body_review(saved))
    document = document.complete_substage(BODY_REVIEW)
    if checkpoint is not None:
        checkpoint(document)
    return document


def _validate_and_apply(
    source: str,
    root: FullCitationVariant,
    context: BodyReviewContext,
    result: BodyCorroborationResult,
) -> tuple[FullCitationVariant, BodyCorroborationReview]:
    grounded = GroundedBodyReview(None, None, {})
    decision = result.decision
    if decision is not None:
        try:
            grounded = context.validate_decision(decision)
        except ValueError as error:
            result = BodyCorroborationResult(attempts=result.attempts, failure_reason=str(error))
        else:
            root = _apply_readings(source, root, decision, grounded)
    return root, BodyCorroborationReview(
        node_id=root.nodes[-1].id,
        quote_span=grounded.quote_span,
        context_span=grounded.context_span,
        **result.model_dump(),
    )


def _apply_readings(
    source: str, root: FullCitationVariant, decision: BodyCorroborationDecision, grounded: GroundedBodyReview
) -> FullCitationVariant:
    filing = decision.filing
    if filing is None:
        return root
    spans = grounded.corrections
    if isinstance(root, FullDocketCitation) and (span := spans.get("locator")) is not None:
        root = root.with_docket_number(source, span)
    for field in ("case_name", "court", "date"):
        if getattr(filing, field) is None:
            history = getattr(root, field)
            if not history or current_reading(history) is not None:
                root = getattr(root, f"with_{field}_not_stated")()
    prior = current_reading(root.case_name)
    name_span = spans.get("case_name") or (prior.span if prior is not None else None)
    if (
        name_span is not None
        and filing.normalized_case_name is not None
        and (
            prior is None
            or prior.span != name_span
            or not prior.normalizable
            or prior.get_normalized() != filing.normalized_case_name
        )
    ):
        root = root.with_case_name(source, name_span, normalized=filing.normalized_case_name)
    if (court_span := spans.get("court")) is not None:
        root = root.with_court(source, court_span)
    if (date_span := spans.get("date")) is not None:
        root = root.with_date(source, date_span)
    return root
