"""Resolve reporter-family occurrences against their root's saved page index."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from mellea_lrc.model.citation_chronology import citation_chronology
from mellea_lrc.model.citations import (
    CitationVariant,
    FullReporterCitation,
    IdCitation,
    ShortReporterCitation,
)
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.fields.pin_cite import PinCiteKind
from mellea_lrc.model.citations.history import latest
from mellea_lrc.model.citations.reporter_page_resolution import (
    MAX_PINPOINT_LABELS,
    OpinionPageReference,
    ReporterCitationPageResolution,
    ReporterPageCandidates,
    ReporterPageResolutionOutcome,
    classify_page_candidates,
    match_indexed_page,
)
from mellea_lrc.model.citations.reporter_page_resolution import RESOLVE_REPORTER_PAGES as SUBSTAGE
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.index_reporter_root_opinion_pages import SUBSTAGE as INDEX_SUBSTAGE
from mellea_lrc.workflows.index_reporter_root_opinion_pages import index_reporter_root_opinion_pages

_REASONS = {
    ReporterPageResolutionOutcome.RESOLVED: "Each requested page matches one confirmed reporter source",
    ReporterPageResolutionOutcome.AMBIGUOUS: "Page candidates span several writings or unconfirmed pagination",
    ReporterPageResolutionOutcome.UNLOCATED: "At least one requested label has no matching index entry",
    ReporterPageResolutionOutcome.NO_PIN: "No written pinpoint or immediately inherited Id. pinpoint",
    ReporterPageResolutionOutcome.UNNORMALIZABLE: "The locator or pinpoint could not be normalized",
    ReporterPageResolutionOutcome.RANGE_TOO_LARGE: "The pinpoint range exceeds the page-resolution budget",
}


@dataclass(frozen=True, slots=True)
class _ReadingSources:
    locator: FullReporterCitation | ShortReporterCitation
    pin: CitationVariant | None


def _resolve(
    citation: CitationVariant, root: FullReporterCitation, sources: _ReadingSources
) -> ReporterCitationPageResolution:
    index = root.reporter_root_opinion_page_index
    assert index is not None
    locator_reading = sources.locator.locator[-1]
    pin_log = sources.pin.pin_cite if sources.pin is not None else None
    pin_reading = current_reading(pin_log)
    pages: tuple[ReporterPageCandidates, ...] = ()
    if pin_reading is None:
        outcome = ReporterPageResolutionOutcome.NO_PIN
    elif not locator_reading.normalizable or not pin_reading.normalizable:
        outcome = ReporterPageResolutionOutcome.UNNORMALIZABLE
    else:
        targets = pin_reading.get_normalized()
        if sum(target.last - target.first + 1 for target in targets) > MAX_PINPOINT_LABELS:
            outcome = ReporterPageResolutionOutcome.RANGE_TOO_LARGE
        else:
            locator = locator_reading.get_normalized()
            indexed_candidates: dict[tuple[PinCiteKind, str], list[OpinionPageReference]] = {}
            kinds = {target.kind for target in targets}
            for opinion in index.opinions:
                for page_index, page in enumerate(opinion.pages):
                    label_text = page.label.lstrip("*¶").strip()
                    if not label_text.isascii() or not label_text.isdecimal():
                        continue
                    for kind in kinds:
                        confirmed = match_indexed_page(
                            page, label=label_text, kind=kind, volume=locator.volume, edition=locator.edition
                        )
                        if confirmed is not None:
                            indexed_candidates.setdefault((kind, label_text), []).append(
                                OpinionPageReference(
                                    opinion_id=opinion.opinion_id,
                                    page_index=page_index,
                                    pagination_confirmed=confirmed,
                                )
                            )
            pages = tuple(
                ReporterPageCandidates(
                    target_index=target_index,
                    label=label,
                    kind=target.kind,
                    candidates=tuple(indexed_candidates.get((target.kind, str(label)), ())),
                )
                for target_index, target in enumerate(targets)
                for label in range(target.first, target.last + 1)
            )
            outcome = classify_page_candidates(pages)
    return ReporterCitationPageResolution(
        node_id=citation.nodes[-1].id,
        root_id=root.id,
        page_index_node_id=index.node_id,
        locator_citation_id=sources.locator.id,
        locator_reading_index=len(sources.locator.locator) - 1,
        pin_citation_id=sources.pin.id if sources.pin is not None else None,
        pin_reading_index=len(pin_log) - 1 if pin_log else None,
        outcome=outcome,
        pages=pages,
        reason=_REASONS[outcome],
    )


def _resolution_sources(
    document: Document,
) -> Iterator[tuple[CitationVariant, FullReporterCitation, _ReadingSources]]:
    roots = {
        root.id: root
        for root in document.roots
        if isinstance(root, FullReporterCitation) and root.reporter_root_opinion_page_index is not None
    }
    prior_root: str | None = None
    prior_sources: _ReadingSources | None = None
    for _, _, citation in citation_chronology(document.text, document.citations):
        root_id = latest(citation.root_id) if citation is not None else None
        if citation is None or root_id is None or root_id not in roots:
            prior_root, prior_sources = None, None
            continue
        root = roots[root_id]
        locator = citation if isinstance(citation, (FullReporterCitation, ShortReporterCitation)) else root
        pin = citation if current_reading(citation.pin_cite) is not None else None
        if isinstance(citation, IdCitation) and prior_root == root_id and prior_sources is not None:
            locator = prior_sources.locator
            if pin is None:
                pin = prior_sources.pin
        sources = _ReadingSources(locator, pin)
        yield citation, root, sources
        prior_root, prior_sources = root_id, sources


def require_current_reporter_page_resolutions(document: Document) -> None:
    """Reject stale locator, pinpoint, attachment, or authority bindings on reuse."""
    if SUBSTAGE not in document.substage_runs or INDEX_SUBSTAGE not in document.substage_runs:
        raise ValueError("Resolve reporter citation pages before using their saved evidence")
    # Reusing the completed index also checks its reporter identity decisions.
    index_reporter_root_opinion_pages(document)
    saved = {citation.id for citation in document.citations if citation.reporter_page_resolutions}
    current = set()
    for citation, root, sources in _resolution_sources(document):
        current.add(citation.id)
        if not citation.reporter_page_resolutions:
            raise ValueError("Rewind before page resolution to use changed reporter occurrences")
        resolution = citation.reporter_page_resolutions[-1]
        index = root.reporter_root_opinion_page_index
        assert index is not None
        pin = sources.pin
        if (
            resolution.root_id != root.id
            or resolution.page_index_node_id != index.node_id
            or resolution.locator_citation_id != sources.locator.id
            or resolution.locator_reading_index != len(sources.locator.locator) - 1
            or resolution.pin_citation_id != (pin.id if pin is not None else None)
            or resolution.pin_reading_index != (len(pin.pin_cite or ()) - 1 if pin is not None else None)
        ):
            raise ValueError("Rewind before page resolution to use changed reporter or pinpoint readings")
    if saved != current:
        raise ValueError("Rewind before page resolution to use changed reporter occurrences")


def resolve_reporter_citation_pages(document: Document, *, checkpoint: Checkpoint | None = None) -> Document:
    """Save per-occurrence page candidates, retaining ambiguous writing choices."""
    document._ensure_substage_open(SUBSTAGE)
    if INDEX_SUBSTAGE not in document.substage_runs or document._pending_substages():
        raise ValueError("Index reporter-root opinion pages before resolving citations")
    # A completed index can be reused only with its bound reporter decisions.
    index_reporter_root_opinion_pages(document)
    for citation, root, sources in _resolution_sources(document):
        recorded = citation.record(SUBSTAGE)
        document = document.replace_citation(
            recorded.with_reporter_page_resolution(_resolve(recorded, root, sources))
        )
    document = document.complete_substage(SUBSTAGE)
    if checkpoint is not None:
        checkpoint(document)
    return document
