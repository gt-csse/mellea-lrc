"""Review possible same-case docket roots before retrieving identity evidence."""

from __future__ import annotations

import json
from collections.abc import Awaitable
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Protocol

from mellea_lrc.extraction.form_roots import SUBSTAGE as ROOT_GROUPING
from mellea_lrc.matching.docket_numbers import MINIMUM_SIMILARITY_PERCENT, docket_number_similarity
from mellea_lrc.model.citation_windows import after, before
from mellea_lrc.model.citations.docket_root_review import (
    SUBSTAGE,
    DocketRootPartition,
    DocketRootReview,
    DocketRootReviewResult,
)
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.full_docket import FullDocketCitation
from mellea_lrc.model.citations.history import latest
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.grow_roots import Checkpoint

if TYPE_CHECKING:
    from mellea import MelleaSession


@dataclass(frozen=True, slots=True)
class DocketRootContext:
    """The source-ordered docket roots in one similarity neighborhood."""

    document: Document
    roots: tuple[FullDocketCitation, ...]

    def validate_decision(self, decision: DocketRootPartition) -> None:
        """Reject partitions that do not cover this neighborhood."""
        decision.validate_candidate_count(len(self.roots))

    def filing_candidates(self) -> list[dict[str, str | int | None]]:
        """Supply locator text and bounded filing context for each root."""
        candidates = []
        for index, root in enumerate(self.roots):
            name = current_reading(root.case_name)
            court = current_reading(root.court)
            date = current_reading(root.date)
            candidates.append(
                {
                    "index": index,
                    "locator": root.locator[-1].quote,
                    "docket_number": _written_number(self.document, root),
                    "case_name": name.quote if name is not None else None,
                    "court": court.quote if court is not None else None,
                    "court_id": court.get_normalized().id
                    if court is not None and court.normalizable
                    else None,
                    "date": date.quote if date is not None else None,
                    "before_locator": before(self.document, root, 180)[0],
                    "after_locator": after(self.document, root, 140)[0],
                }
            )
        return candidates


class DocketRootReviewer(Protocol):
    def __call__(
        self, context: DocketRootContext
    ) -> Awaitable[DocketRootPartition | DocketRootReviewResult]: ...


@dataclass(slots=True)
class MelleaDocketRootReviewer:
    """Run structured partition review with Mellea's repair requirements."""

    session: MelleaSession | None = None
    max_attempts: int = 3
    max_tokens: int = 8000

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.max_tokens < 1:
            raise ValueError("Docket root review requires positive attempt and token limits")

    async def __call__(self, context: DocketRootContext) -> DocketRootReviewResult:
        from mellea_lrc.llm import InstructIvrSpec, start_mellea_session_from_env
        from mellea_lrc.llm.identity_review import run_identity_review

        if self.session is None:
            self.session = start_mellea_session_from_env()
        spec = InstructIvrSpec(
            description="Partition these docket citations by cited case identity.\n\n{{candidates}}",
            prefix=(
                "Use the written docket numbers, parties, courts, dates, and filing context. "
                "Put citations in one group only when they refer to the same case. "
                "Use singleton groups for distinct or uncertain cases. "
                "Include every supplied index exactly once and explain the partition."
            ),
            user_variables={"candidates": json.dumps(context.filing_candidates(), ensure_ascii=False)},
        )
        decision, failure, attempts = await run_identity_review(
            self.session,
            spec,
            DocketRootPartition,
            validate=context.validate_decision,
            max_attempts=self.max_attempts,
            max_tokens=self.max_tokens,
            review_key=(SUBSTAGE, context.roots[0].id),
        )
        return DocketRootReviewResult(decision=decision, failure_reason=failure, attempts=attempts)


def _written_number(document: Document, citation: FullDocketCitation) -> str:
    span = citation.locator[-1].number_span
    return document.text[span.start : span.end]


def _candidate_components(document: Document) -> tuple[tuple[FullDocketCitation, ...], ...]:
    roots = tuple(root for root in document.roots if isinstance(root, FullDocketCitation))
    numbers = tuple(_written_number(document, root) for root in roots)
    parents = list(range(len(roots)))

    def representative(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left, right in combinations(range(len(roots)), 2):
        if docket_number_similarity(numbers[left], numbers[right]) >= MINIMUM_SIMILARITY_PERCENT:
            parents[representative(right)] = representative(left)

    groups: dict[int, list[FullDocketCitation]] = {}
    for index, root in enumerate(roots):
        groups.setdefault(representative(index), []).append(root)
    return tuple(tuple(group) for group in groups.values() if len(group) > 1)


def _apply_review(document: Document, context: DocketRootContext, result: DocketRootReviewResult) -> Document:
    if result.decision is not None:
        try:
            context.validate_decision(result.decision)
        except ValueError as exc:
            result = DocketRootReviewResult(failure_reason=str(exc), attempts=result.attempts)
    root_ids = tuple(root.id for root in context.roots)
    anchor = context.roots[0].record(SUBSTAGE)
    review = DocketRootReview(
        node_id=anchor.nodes[-1].id,
        candidate_ids=root_ids,
        **result.model_dump(mode="python"),
    )
    document = document.replace_citation(anchor.with_docket_root_review(review))
    reassigned = review.root_changes()
    for citation in document.full_locators:
        if (destination := reassigned.get(latest(citation.root_id) or "")) is not None:
            document = document.replace_citation(citation.record(SUBSTAGE).with_root(destination))
    return document


async def reassign_docket_roots(
    document: Document,
    *,
    reviewer: DocketRootReviewer | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Partition similar docket roots and move their occurrences together."""
    if SUBSTAGE in document.substage_runs:
        return document
    if ROOT_GROUPING not in document.substage_runs or document._pending_substages():
        raise ValueError("Complete root grouping before reviewing docket roots")
    prior_lookup = any(
        root.docket_lookup is not None for root in document.roots if isinstance(root, FullDocketCitation)
    )
    if prior_lookup or any(latest(citation.root_id) is not None for citation in document.short_citations):
        raise ValueError("Review docket roots before lookup or short-form attribution")

    for roots in _candidate_components(document):
        context = DocketRootContext(document, roots)
        if reviewer is None:
            reviewer = MelleaDocketRootReviewer()
        response = await reviewer(context)
        result = (
            response
            if isinstance(response, DocketRootReviewResult)
            else DocketRootReviewResult(decision=response)
        )
        document = _apply_review(document, context, result)
    document = document.complete_substage(SUBSTAGE)
    if checkpoint is not None:
        checkpoint(document)
    return document
