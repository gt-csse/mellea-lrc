"""Choose representative writings for ambiguous saved reporter pages."""

from __future__ import annotations

import json
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mellea_lrc.model.citations import CitationVariant, FullReporterCitation, ShortReporterCitation
from mellea_lrc.model.citations.reporter_opinion_review import SELECT_REPORTER_OPINIONS as SUBSTAGE
from mellea_lrc.model.citations.reporter_opinion_review import (
    ReporterCitationOpinionDecision,
    ReporterCitationOpinionResult,
    ReporterCitationOpinionReview,
    ambiguous_page_indices,
)
from mellea_lrc.model.citations.reporter_page_resolution import (
    RESOLVE_REPORTER_PAGES,
    ReporterCitationPageResolution,
)
from mellea_lrc.model.citations.reporter_pages import OPINION_PAGE_INDEX
from mellea_lrc.model.document import Document
from mellea_lrc.model.span import is_within
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.index_reporter_root_opinion_pages import index_reporter_root_opinion_pages

if TYPE_CHECKING:
    from mellea import MelleaSession

_MAX_REVIEW_PAGES = 12
_MAX_REVIEW_CANDIDATES = 24
_FILING_CONTEXT_CHARS = 500
_PAGE_EXCERPT_CHARS = 1200

_PREFIX = (
    "Choose a representative writing for each supplied ambiguous reporter page. Use the citation context "
    "and only the saved candidates for that page. A combined opinion and separate writings can contain "
    "the same text. Judge which writing the occurrence refers to using its author, parenthetical, quotation, "
    "or surrounding discussion. Candidate order and writing type alone cannot establish the intended source. "
    "A pinpoint range can span different writings. Keep each supplied page_index and return exactly one "
    "of its candidate_index values or null if the evidence cannot settle the choice. A printed label by "
    "itself does not confirm an unknown reporter namespace. Do not infer a missing page or judge "
    "substantive support. Give a brief reason for the choices."
)


@dataclass(frozen=True, slots=True)
class ReporterCitationOpinionContext:
    """Bounded exact filing and opinion excerpts for one occurrence."""

    citation_id: str
    resolution: ReporterCitationPageResolution
    request: str

    @classmethod
    def from_document(
        cls,
        document: Document,
        citation: CitationVariant,
        *,
        by_id: dict[str, CitationVariant],
    ) -> ReporterCitationOpinionContext:
        resolution = citation.reporter_page_resolutions[-1]
        root = by_id[resolution.root_id]
        locator = by_id[resolution.locator_citation_id]
        pin = by_id.get(resolution.pin_citation_id or "")
        if (
            not isinstance(root, FullReporterCitation)
            or root.reporter_root_opinion_page_index is None
            or root.reporter_root_opinion_retrieval is None
            or not isinstance(locator, (FullReporterCitation, ShortReporterCitation))
            or pin is None
            or pin.pin_cite is None
            or resolution.pin_reading_index is None
        ):
            raise ValueError("Opinion selection requires its bound page index and source readings")
        indexed = {opinion.opinion_id: opinion for opinion in root.reporter_root_opinion_page_index.opinions}
        retrieved = {
            opinion.opinion_id: opinion.response for opinion in root.reporter_root_opinion_retrieval.opinions
        }
        requests = []
        for index in ambiguous_page_indices(resolution):
            requested = resolution.pages[index]
            candidates = []
            for candidate_index, reference in enumerate(requested.candidates):
                opinion = indexed[reference.opinion_id]
                page = opinion.pages[reference.page_index]
                source = retrieved[reference.opinion_id]
                start = page.span.start
                candidates.append(
                    {
                        "candidate_index": candidate_index,
                        "opinion_id": reference.opinion_id,
                        "opinion_page_index": reference.page_index,
                        "opinion_type": source.opinion_type if source is not None else None,
                        "indexed_label": page.label,
                        "indexed_kind": page.kind,
                        "indexed_edition": page.edition,
                        "indexed_volume": page.volume,
                        "pagination_confirmed": reference.pagination_confirmed,
                        "excerpt_offset": start,
                        "excerpt": opinion.text[start : min(page.span.end, start + _PAGE_EXCERPT_CHARS)],
                    }
                )
            requests.append(
                {
                    "page_index": index,
                    "label": requested.label,
                    "kind": requested.kind,
                    "candidates": candidates,
                }
            )
        span = citation.site_span
        start = max(0, span.start - _FILING_CONTEXT_CHARS)
        context = {
            "citation": document.text[span.start : span.end],
            "filing_offset": start,
            "filing_context": document.text[start : span.end + _FILING_CONTEXT_CHARS],
            "reporter_locator": locator.locator[resolution.locator_reading_index].quote,
            "written_pinpoint": pin.pin_cite[resolution.pin_reading_index].quote,
            "requested_pages": requests,
        }
        return cls(citation.id, resolution, json.dumps(context, ensure_ascii=False))


class ReporterCitationOpinionReviewer(Protocol):
    def __call__(
        self, context: ReporterCitationOpinionContext
    ) -> Awaitable[ReporterCitationOpinionDecision | ReporterCitationOpinionResult]: ...


@dataclass(slots=True)
class MelleaReporterCitationOpinionReviewer:
    """Model selection with strict responses, repair feedback, and journal replay."""

    session: MelleaSession | None = None
    max_attempts: int = 3
    max_tokens: int = 2000

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.max_tokens < 1:
            raise ValueError("Opinion selection needs positive attempt and token limits")

    async def __call__(self, context: ReporterCitationOpinionContext) -> ReporterCitationOpinionResult:
        from mellea_lrc.llm import InstructIvrSpec, start_mellea_session_from_env
        from mellea_lrc.llm.identity_review import run_identity_review

        if self.session is None:
            self.session = start_mellea_session_from_env()
        decision, failure, attempts = await run_identity_review(
            self.session,
            InstructIvrSpec(
                description="Select representatives for the supplied pinpoint pages:\n{{request}}",
                prefix=_PREFIX,
                user_variables={"request": context.request},
            ),
            ReporterCitationOpinionDecision,
            validate=lambda decision: decision.validate_resolution(context.resolution),
            max_attempts=self.max_attempts,
            max_tokens=self.max_tokens,
            review_key=(SUBSTAGE, context.citation_id),
            validation_description="Select only supplied candidates and account for each ambiguous page.",
        )
        return ReporterCitationOpinionResult(decision=decision, failure_reason=failure, attempts=attempts)


def _resolution_inputs(citation: CitationVariant) -> tuple[object, ...]:
    locator = citation.locator if isinstance(citation, (FullReporterCitation, ShortReporterCitation)) else ()
    return citation.id, citation.root_id, locator, citation.pin_cite, citation.reporter_page_resolutions


async def select_reporter_citation_opinions(
    document: Document,
    *,
    reviewer: ReporterCitationOpinionReviewer | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Record model choices for ambiguous pages after deterministic resolution."""
    runs = document.substage_runs
    if OPINION_PAGE_INDEX not in runs or RESOLVE_REPORTER_PAGES not in runs or document._pending_substages():
        raise ValueError("Resolve reporter citation pages before opinion selection")
    index_reporter_root_opinion_pages(document)
    resolved = document.get_substage(RESOLVE_REPORTER_PAGES)
    if tuple(map(_resolution_inputs, document.citations)) != tuple(
        map(_resolution_inputs, resolved.citations)
    ):
        raise ValueError("Rewind before page resolution after changing citation readings or attachments")
    if SUBSTAGE in runs:
        return document

    by_id = {citation.id: citation for citation in document.citations}
    for citation in document.citations:
        if not citation.reporter_page_resolutions or is_within(citation.site_span, document.index_spans):
            continue
        resolution = citation.reporter_page_resolutions[-1]
        ambiguous = ambiguous_page_indices(resolution)
        if not ambiguous:
            continue
        if (
            len(ambiguous) > _MAX_REVIEW_PAGES
            or sum(len(resolution.pages[index].candidates) for index in ambiguous) > _MAX_REVIEW_CANDIDATES
        ):
            result = ReporterCitationOpinionResult(
                failure_reason="Opinion selection exceeds its candidate budget"
            )
        else:
            if reviewer is None:
                reviewer = MelleaReporterCitationOpinionReviewer()
            context = ReporterCitationOpinionContext.from_document(document, citation, by_id=by_id)
            response = await reviewer(context)
            result = (
                response
                if isinstance(response, ReporterCitationOpinionResult)
                else ReporterCitationOpinionResult(decision=response)
            )
            result = ReporterCitationOpinionResult.model_validate(result)
            if result.decision is not None:
                try:
                    result.decision.validate_resolution(resolution)
                except ValueError as exc:
                    result = ReporterCitationOpinionResult(failure_reason=str(exc), attempts=result.attempts)
        recorded = citation.record(SUBSTAGE)
        review = ReporterCitationOpinionReview(
            node_id=recorded.nodes[-1].id,
            resolution_index=len(citation.reporter_page_resolutions) - 1,
            **result.model_dump(),
        )
        document = document.replace_citation(recorded.with_reporter_opinion_review(review))

    document = document.complete_substage(SUBSTAGE)
    if checkpoint is not None:
        checkpoint(document)
    return document
