"""Review source docket locator proposals before reading citation fields."""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mellea_lrc.extraction.docket_locator_candidates import DocketLocatorCandidate, docket_locator_candidates
from mellea_lrc.model.citations import FullDocketCitation
from mellea_lrc.model.docket_locator_review import (
    DocketLocatorDecision,
    DocketLocatorReview,
    DocketLocatorReviewResult,
)
from mellea_lrc.model.document import Document
from mellea_lrc.model.execution import DOCKET_LOCATOR_REVIEW_SUBSTAGE as SUBSTAGE
from mellea_lrc.model.execution import GROW_ROOTS_STAGES

if TYPE_CHECKING:
    from mellea import MelleaSession

_PREFIX = (
    "Decide whether the proposed span cites a court case or proceeding by its docket number. "
    "Filing entries, exhibits, statutes, and internal document references are not case docket citations. "
    "For an accepted site, quote the entire proposed locator and its docket-number portion as written. "
    "For a declined site, leave both quotes null. Give a short reason for either decision."
)


class DocketLocatorReviewer(Protocol):
    def __call__(
        self, candidate: DocketLocatorCandidate
    ) -> Awaitable[DocketLocatorDecision | DocketLocatorReviewResult]: ...


@dataclass(slots=True)
class MelleaDocketLocatorReviewer:
    """Review one source window using the shared repair loop and run journal."""

    session: MelleaSession | None = None
    max_attempts: int = 3
    max_tokens: int = 800

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.max_tokens < 1:
            raise ValueError("Docket locator review requires positive attempt and token limits")

    async def __call__(self, candidate: DocketLocatorCandidate) -> DocketLocatorReviewResult:
        from mellea_lrc.llm import InstructIvrSpec, start_mellea_session_from_env
        from mellea_lrc.llm.identity_review import run_identity_review

        if self.session is None:
            self.session = start_mellea_session_from_env()
        spec = InstructIvrSpec(
            description="Proposed locator: {{locator}}\nDocket-number portion: {{number}}\n\nFiling:\n{{context}}",
            prefix=_PREFIX,
            user_variables={
                "locator": candidate.locator,
                "number": candidate.docket_number,
                "context": candidate.context,
            },
        )
        decision, failure, attempts = await run_identity_review(
            self.session,
            spec,
            DocketLocatorDecision,
            validate=lambda decision: decision.validate_quotes(candidate.locator, candidate.docket_number),
            max_attempts=self.max_attempts,
            max_tokens=self.max_tokens,
            review_key=(SUBSTAGE, candidate.citation_id),
            validation_description="Return a valid structured decision with any locator quotes grounded in the filing.",
        )
        return DocketLocatorReviewResult(decision=decision, failure_reason=failure, attempts=attempts)


def _record(
    candidate: DocketLocatorCandidate, response: DocketLocatorDecision | DocketLocatorReviewResult
) -> DocketLocatorReview:
    result = (
        response
        if isinstance(response, DocketLocatorReviewResult)
        else DocketLocatorReviewResult(decision=response)
    )
    result = DocketLocatorReviewResult.model_validate(result)
    if result.decision is not None:
        try:
            result.decision.validate_quotes(candidate.locator, candidate.docket_number)
        except ValueError as exc:
            result = DocketLocatorReviewResult(failure_reason=str(exc), attempts=result.attempts)
    return DocketLocatorReview(
        locator_span=candidate.locator_span, number_span=candidate.number_span, **result.model_dump()
    )


async def hunt_docket_locators(
    document: Document, *, reviewer: DocketLocatorReviewer | None = None
) -> Document:
    """Add only approved source sites and commit all reviews as one substage."""
    if SUBSTAGE in document.substage_runs:
        raise ValueError(f"Substage already completed: {SUBSTAGE}")
    if (
        document.substage_runs != GROW_ROOTS_STAGES[0].substages
        or document.stage_runs
        or document._pending_substages()
    ):
        raise ValueError("Complete both rule locator steps before docket review and field reading")

    reviews = []
    for candidate in docket_locator_candidates(document):
        if reviewer is None:
            reviewer = MelleaDocketLocatorReviewer()
        reviews.append(_record(candidate, await reviewer(candidate)))
    # Review the bounded set first, then commit one checkpoint. The journal
    # retains completed paid reviews if a request interrupts this substage.
    for review in reviews:
        if review.accepted:
            document = document.add_citation(
                FullDocketCitation.from_locator(
                    citation_id=review.citation_id,
                    substage=SUBSTAGE,
                    source=document.text,
                    span=review.locator_span,
                    number_span=review.number_span,
                )
            )
    recorded = type(document).model_validate(
        {**document.model_dump(mode="python"), "docket_locator_reviews": tuple(reviews)}
    )
    return recorded.complete_substage(SUBSTAGE)
