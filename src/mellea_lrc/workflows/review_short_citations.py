"""Review short-form attribution and reread fields before resolving pinpoints."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Protocol

from mellea_lrc.extraction.attribute_short_citations import SUBSTAGE as RULE_ATTRIBUTION
from mellea_lrc.model.citation_chronology import citation_chronology
from mellea_lrc.model.citations import FullCitation, FullReporterCitation, IdCitation, ShortReporterCitation
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.history import latest
from mellea_lrc.model.citations.reporter_page_resolution import RESOLVE_REPORTER_PAGES
from mellea_lrc.model.citations.review import FieldReviewAction
from mellea_lrc.model.citations.short import ShortCitation
from mellea_lrc.model.citations.short_review import REVIEW_SHORT_CITATIONS as SUBSTAGE
from mellea_lrc.model.citations.short_review import (
    ShortCitationDecision,
    ShortCitationReview,
    ShortCitationReviewResult,
)
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.short_citation_review_context import ShortCitationReviewContext


class ShortCitationReviewer(Protocol):
    def __call__(
        self, context: ShortCitationReviewContext
    ) -> Awaitable[ShortCitationDecision | ShortCitationReviewResult]: ...


def _candidates(
    citation: ShortCitation,
    roots: dict[str, FullCitation],
    preceding_root: str | None,
    reporter_roots: dict[tuple[int, str], set[str]],
) -> tuple[FullCitation, ...]:
    if isinstance(citation, IdCitation):
        return (roots[preceding_root],) if preceding_root in roots else ()
    if isinstance(citation, ShortReporterCitation):
        locator = citation.locator[-1]
        if not locator.normalizable:
            return ()
        value = locator.get_normalized()
        ids = reporter_roots.get((value.volume, value.edition), set())
    else:
        ids = set(citation.attributions[-1].candidate_root_ids) if citation.attributions else set()
        attached = latest(citation.root_id)
        if attached in roots:
            ids.add(attached)
        if not ids:
            return tuple(roots.values())
    return tuple(root for root in roots.values() if root.id in ids)


def _source_boundary(citation, offset: int, *, before: bool) -> int:
    if citation is None:
        return offset
    if before:
        name = current_reading(citation.case_name)
        return min(offset, name.span.start) if name is not None else offset
    for field in ("pin_cite", "court", "date", "entry"):
        reading = current_reading(getattr(citation, field, None))
        if reading is not None and reading.span is not None:
            offset = max(offset, reading.span.end)
    return offset


def _apply_review(context: ShortCitationReviewContext, result: ShortCitationReviewResult) -> ShortCitation:
    citation = context.citation
    if isinstance(citation, IdCitation):
        current_root = context.candidate_root_ids[0] if context.candidate_root_ids else None
        if latest(citation.root_id) != current_root:
            citation = citation.record(SUBSTAGE).with_attribution(
                context.candidate_root_ids,
                "Recomputed Id. from the reviewed citation order",
                root_id=current_root,
            )
    citation = citation.record(SUBSTAGE)
    decision = result.decision
    if decision is not None:
        try:
            corrections = context.validate_decision(decision)
        except ValueError as exc:
            result = ShortCitationReviewResult(failure_reason=str(exc), attempts=result.attempts)
        else:
            root = (
                context.candidate_root_ids[decision.root_index] if decision.root_index is not None else None
            )
            citation = citation.with_attribution(context.candidate_root_ids, decision.reason, root_id=root)
            for field in ("case_name", "pin_cite"):
                if span := corrections.get(field):
                    citation = getattr(citation, f"with_{field}")(context.source, span)
                elif getattr(decision, field).action is FieldReviewAction.NOT_STATED:
                    citation = getattr(citation, f"with_{field}_not_stated")()
    return citation.with_short_review(
        ShortCitationReview(
            node_id=citation.nodes[-1].id,
            candidate_root_ids=context.candidate_root_ids,
            case_name_window=context.case_name_window,
            pin_cite_window=context.pin_cite_window,
            **result.model_dump(mode="python"),
        )
    )


async def review_short_citations(
    document: Document,
    *,
    reviewer: ShortCitationReviewer | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Review saved short citations in source order and commit one replayable checkpoint."""
    runs = document.substage_runs
    if RULE_ATTRIBUTION not in runs or document._pending_substages():
        raise ValueError("Complete deterministic short citation attribution before model review")
    if SUBSTAGE in runs:
        return document
    if RESOLVE_REPORTER_PAGES in runs:
        raise ValueError("Rewind to before reporter page resolution to review short citations")

    roots = {root.id: root for root in document.roots}
    reporter_roots: dict[tuple[int, str], set[str]] = {}
    seen_roots: set[str] = set()
    prior_root = None
    prior_site = None
    prior_end = 0
    source = document.text
    chronology = citation_chronology(source, document.citations)
    for index, (start, end, citation) in enumerate(chronology):
        if isinstance(citation, FullCitation):
            root_id = latest(citation.root_id)
            if root_id in roots:
                seen_roots.add(root_id)
                locator = citation.locator[-1]
                if isinstance(citation, FullReporterCitation) and locator.normalizable:
                    value = locator.get_normalized()
                    reporter_roots.setdefault((value.volume, value.edition), set()).add(root_id)
        elif isinstance(citation, ShortCitation) and roots:
            following = chronology[index + 1] if index + 1 < len(chronology) else (len(source), 0, None)
            context = ShortCitationReviewContext.from_source(
                source,
                citation,
                _candidates(
                    citation, roots, prior_root if prior_root in seen_roots else None, reporter_roots
                ),
                left=prior_end,
                right=_source_boundary(following[2], following[0], before=True),
                preceding_site=prior_site,
            )
            if reviewer is None:
                from mellea_lrc.workflows.short_citation_review_mellea import MelleaShortCitationReviewer

                reviewer = MelleaShortCitationReviewer()
            response = await reviewer(context)
            result = (
                response
                if isinstance(response, ShortCitationReviewResult)
                else ShortCitationReviewResult(decision=response)
            )
            citation = _apply_review(context, result)
            document = document.replace_citation(citation)
        prior_root = latest(citation.root_id) if citation is not None else None
        prior_site = source[start:end]
        prior_end = max(prior_end, _source_boundary(citation, end, before=False))
    document = document.complete_substage(SUBSTAGE)
    if checkpoint is not None:
        checkpoint(document)
    return document
