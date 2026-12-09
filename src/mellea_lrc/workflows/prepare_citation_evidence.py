"""Prepare grounded filing and opinion evidence for native content review."""

from __future__ import annotations

from mellea_lrc.model.citations.citation_content import (
    CONTENT_EVIDENCE,
    PROPOSITION_READING,
    ReporterCitationContentEvidence,
    classify_content_evidence,
    confirmed_pages,
)
from mellea_lrc.model.citations.reporter_page_resolution import RESOLVE_REPORTER_PAGES
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.read_reporter_citation_propositions import (
    PropositionReviewer,
    read_reporter_citation_propositions,
)
from mellea_lrc.workflows.resolve_reporter_citation_pages import (
    require_current_reporter_page_resolutions,
    resolve_reporter_citation_pages,
)

_RUNS = (RESOLVE_REPORTER_PAGES, PROPOSITION_READING, CONTENT_EVIDENCE)


async def prepare_citation_evidence(
    document: Document,
    *,
    proposition_reviewer: PropositionReviewer | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Resume page resolution, filing proposition reading and evidence preparation."""
    runs = _check_order(document)
    if RESOLVE_REPORTER_PAGES not in runs:
        document = resolve_reporter_citation_pages(document, checkpoint=checkpoint)
    document = await read_reporter_citation_propositions(
        document, reviewer=proposition_reviewer, checkpoint=checkpoint
    )
    return prepare_reporter_citation_evidence(document, checkpoint=checkpoint)


def prepare_reporter_citation_evidence(
    document: Document, *, checkpoint: Checkpoint | None = None
) -> Document:
    """Bind each prepared use to its recorded propositions and page sources."""
    runs = _check_order(document)
    if PROPOSITION_READING not in runs:
        raise ValueError("Read the filing propositions before preparing content evidence")
    require_current_reporter_page_resolutions(document)
    if CONTENT_EVIDENCE in runs:
        return document
    for citation in document.citations:
        if not citation.reporter_page_resolutions:
            continue
        resolution_index = len(citation.reporter_page_resolutions) - 1
        resolution = citation.reporter_page_resolutions[resolution_index]
        proposition_index = next(
            (
                index
                for index, passage in enumerate(citation.reporter_propositions)
                if passage.resolution_index == resolution_index
            ),
            None,
        )
        proposition = (
            citation.reporter_propositions[proposition_index] if proposition_index is not None else None
        )
        recorded = citation.record(CONTENT_EVIDENCE)
        evidence = ReporterCitationContentEvidence(
            node_id=recorded.nodes[-1].id,
            root_id=resolution.root_id,
            resolution_index=resolution_index,
            proposition_index=proposition_index,
            pages=confirmed_pages(resolution),
            outcome=classify_content_evidence(resolution, proposition),
        )
        document = document.replace_citation(recorded.with_reporter_content_evidence(evidence))
    document = document.complete_substage(CONTENT_EVIDENCE)
    if checkpoint is not None:
        checkpoint(document)
    return document


def _check_order(document: Document) -> tuple[str, ...]:
    completed = tuple(name for name in document.substage_runs if name in _RUNS)
    if completed != _RUNS[: len(completed)] or document._pending_substages():
        raise ValueError("Prepare citation evidence from an ordered, completed checkpoint")
    return completed
