"""Record written short-form occurrences on a native document."""

import re
from bisect import bisect_right
from collections.abc import Iterator

from eyecite.models import CitationBase
from eyecite.models import IdCitation as EyeciteIdCitation

from mellea_lrc.extraction.reference_citations import reference_spans
from mellea_lrc.model.citations import (
    IdCitation,
    ReferenceCitation,
    ShortCitationKind,
    ShortReporterCitation,
    SupraCitation,
)
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.short import ShortCitation
from mellea_lrc.model.document import Document
from mellea_lrc.model.span import Span
from mellea_lrc.parsing.events import events
from mellea_lrc.parsing.pin_cite import pin_after
from mellea_lrc.parsing.reporters import short_reporter_readings
from mellea_lrc.parsing.supra import supra_readings

SUBSTAGE = "discover_short_citations"
_ID_PIN_JOIN = re.compile(r"\s*,?\s*(?:at\s*|(?=[¶*]))", re.I)


def _source_names(document: Document) -> tuple[str, ...]:
    names: set[str] = set()
    for citation in document.full_locators:
        reading = current_reading(citation.case_name)
        if reading is None or not reading.normalizable:
            continue
        name = reading.get_normalized()
        names.update(
            value
            for value in (reading.quote, name.plaintiff, name.defendant, name.subject, name.partial)
            if value
        )
    return tuple(sorted(names))


def _short_reporters(source: str) -> Iterator[tuple[Span, Span | None]]:
    for reading in short_reporter_readings(source):
        site = Span(*reading.span)
        page = reading.citation.groups.get("page")
        token_end = reading.citation.token.end
        pinpoint = None
        if page:
            start = token_end - len(page)
            if site.start <= start < token_end <= site.end and source[start:token_end] == page:
                pinpoint = pin_after(source, start, site.end)
        yield site, Span(*pinpoint) if pinpoint is not None else None


def _id_citations(
    source: str, source_events: tuple[CitationBase, ...], bounds: tuple[int, ...]
) -> Iterator[tuple[Span, Span | None]]:
    for event in source_events:
        if not isinstance(event, EyeciteIdCitation):
            continue
        start = event.span()[0]
        end = event.token.end
        following = bisect_right(bounds, start)
        limit = min(end + 100, bounds[following] if following < len(bounds) else len(source))
        if _ID_PIN_JOIN.match(source, end, limit):
            if pinpoint := pin_after(source, end, limit):
                yield Span(start, pinpoint[1]), Span(*pinpoint)
                continue
        yield Span(start, end), None


def _written_occurrences(
    document: Document,
) -> Iterator[tuple[type[ShortCitation], ShortCitationKind, Span, Span | None]]:
    source = document.text
    source_events = events(source)
    bounds = tuple(
        sorted({event.span()[0] for event in source_events} | {c.site_span.start for c in document.citations})
    )
    for site, pinpoint in _short_reporters(source):
        yield ShortReporterCitation, ShortCitationKind.REPORTER, site, pinpoint
    for site, pinpoint in _id_citations(source, source_events, bounds):
        yield IdCitation, ShortCitationKind.ID, site, pinpoint
    for reading in supra_readings(source, names=_source_names(document)):
        pinpoint = Span(*reading.pin_span) if reading.pin_span is not None else None
        yield SupraCitation, ShortCitationKind.SUPRA, Span(*reading.span), pinpoint


def discover_short_citations(document: Document) -> Document:
    """Discover written short forms and name-and-pin references in one checkpoint."""
    document._ensure_substage_open(SUBSTAGE)
    if document._pending_substages():
        raise ValueError("Complete the pending substage before discovering short citations")
    for citation_type, kind, site, pinpoint in _written_occurrences(document):
        if any(site.overlaps(citation.site_span) for citation in document.citations):
            continue
        citation = citation_type.from_source(
            citation_id=f"{kind.value}:{site.start}:{site.end}",
            source=document.text,
            span=site,
            substage=SUBSTAGE,
            pin_span=pinpoint,
        )
        document = document.add_citation(citation)
    for name, pinpoint in reference_spans(document):
        document = document.add_citation(
            ReferenceCitation.from_source(
                citation_id=f"reference:{name.start}:{name.end}",
                source=document.text,
                span=name,
                substage=SUBSTAGE,
                pin_span=pinpoint,
            )
        )
    return document.complete_substage(SUBSTAGE)
