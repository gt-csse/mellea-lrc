"""Read written name-and-pin references using aliases from formed roots."""

import re
from bisect import bisect_left

from eyecite.utils import is_valid_name

from mellea_lrc.extraction.short_citation_names import adjacent_name, name_pattern
from mellea_lrc.model.citation_chronology import citation_chronology
from mellea_lrc.model.citations import CitationVariant, FullCitation, ShortReporterCitation, latest
from mellea_lrc.model.citations.fields.base import CitationField, current_reading
from mellea_lrc.model.document import Document
from mellea_lrc.model.span import Span
from mellea_lrc.parsing.pin_cite import reference_pin_after


def _prefixes(name: str) -> tuple[str, ...]:
    return (name, *(name[: match.start()].rstrip(" ,") for match in re.finditer(r"\s+", name)))


def reference_aliases(document: Document) -> dict[str, set[str]]:
    """Collect current case-name aliases across the filing, including later citations."""
    names: dict[str, set[str]] = {}
    roots = {root.id for root in document.roots}
    for citation in document.full_locators:
        root_id = latest(citation.root_id)
        reading = current_reading(citation.case_name)
        if root_id not in roots or reading is None or not reading.normalizable:
            continue
        name = reading.get_normalized()
        values = {
            reading.quote,
            name.as_citation(),
            name.plaintiff,
            name.defendant,
            name.subject,
            name.partial,
        }
        for party in (name.plaintiff, name.defendant, name.subject):
            if party:
                values.update(part for part in _prefixes(party) if len(part.split()) >= 2)
        if name.plaintiff and name.defendant:
            values.update(
                f"{plaintiff} v. {defendant}"
                for plaintiff in _prefixes(name.plaintiff)
                for defendant in _prefixes(name.defendant)
            )
        for value in values:
            if value:
                names.setdefault(value, set()).add(root_id)
    return names


def reference_roots(name: str, aliases: dict[str, set[str]]) -> set[str]:
    """Use whole source-name matches, retaining every matching root."""
    written = re.compile(name_pattern(name), re.I)
    return {
        root
        for alias, roots in aliases.items()
        if written.search(alias) or re.fullmatch(name_pattern(alias), name, re.I)
        for root in roots
    }


def _occupied_spans(
    document: Document,
    aliases: dict[str, set[str]],
    chronology: list[tuple[int, int, CitationVariant | None]],
) -> list[Span]:
    """Protect written citation sites and source fields already read from them."""
    occupied = [citation.site_span for citation in document.citations]
    previous_end = 0
    for start, end, citation in chronology:
        if isinstance(citation, (FullCitation, ShortReporterCitation)):
            offset = max(previous_end, start - 160)
            if name := adjacent_name(document.text[offset:start], offset, aliases):
                occupied.append(name)
        if isinstance(citation, FullCitation):
            for field_name in type(citation).model_fields:
                entries = getattr(citation, field_name)
                if isinstance(entries, tuple) and entries and isinstance(entries[-1], CitationField):
                    reading = current_reading(entries)
                    if reading is not None and reading.span is not None:
                        occupied.append(reading.span)
        previous_end = max(previous_end, end)
    return occupied


def reference_spans(document: Document) -> list[tuple[Span, Span]]:
    """Find exact name and pinpoint spans outside existing citation sites."""
    aliases = reference_aliases(document)
    if not aliases:
        return []

    source = document.text
    chronology = citation_chronology(source, document.citations)
    boundaries = [start for start, _, _ in chronology]
    occupied = _occupied_spans(document, aliases, chronology)
    candidates: dict[Span, Span] = {}
    for alias in aliases:
        # The name guard rejects trailing periods, including corporate suffixes.
        if not is_valid_name(alias.rstrip(".")):
            continue
        for match in re.finditer(name_pattern(alias), source):
            span = Span(*match.span())
            index = bisect_left(boundaries, span.end)
            following = boundaries[index] if index < len(boundaries) else len(source)
            if pin := reference_pin_after(source, span.end, min(following, span.end + 100)):
                site = Span(span.start, pin[1])
                if not any(site.overlaps(other) for other in occupied):
                    candidates[span] = Span(*pin)
    accepted = []
    for name in sorted(candidates, key=lambda span: (span.start - span.end, span.start)):
        pin = candidates[name]
        site = Span(name.start, pin.end)
        if not any(site.overlaps(other) for other in occupied):
            accepted.append((name, pin))
            occupied.append(site)
    return sorted(accepted, key=lambda item: item[0].start)
