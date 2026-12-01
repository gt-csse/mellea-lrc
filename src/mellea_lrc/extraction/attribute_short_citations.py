"""Attribute written short-form citations to roots using preceding source evidence."""

import re

from mellea_lrc.extraction.discover_short_citations import SUBSTAGE as DISCOVERY
from mellea_lrc.extraction.form_roots import SUBSTAGE as ROOTS
from mellea_lrc.matching.literal_to_regex import fuzzy_literal
from mellea_lrc.model.citations import (
    CitationVariant,
    FullCitation,
    FullReporterCitation,
    IdCitation,
    ShortReporterCitation,
    SupraCitation,
)
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.history import latest
from mellea_lrc.model.citations.short import ShortCitation
from mellea_lrc.model.document import Document
from mellea_lrc.parsing.events import events

SUBSTAGE = "attribute_short_citations"

_NAME_PREFIX = re.compile(r"(?P<name>[A-Z][\w.'’&/-]*(?:\s+[\w.'’&/-]+){0,12})\s*[,(]\s*$")
_SIGNAL = re.compile(r"(?:See(?:\s+also)?|But\s+see|Cf\.|Accord|Compare)\s+", re.I)


def _chronology(document: Document) -> list[tuple[int, int, CitationVariant | None]]:
    """Keep recognized citations without a native occurrence as barriers."""
    stream = [(item.site_span.start, item.site_span.end, item) for item in document.citations]
    for event in events(document.text):
        start, end = event.span()
        if not any(item.site_span.start <= start < item.site_span.end for item in document.citations):
            stream.append((start, end, None))
    return sorted(stream, key=lambda item: (item[0], item[1]))


def _record_name(citation: FullCitation, root_id: str, names: dict[str, set[str]]) -> None:
    reading = current_reading(citation.case_name)
    if reading is None or not reading.normalizable:
        return
    name = reading.get_normalized()
    aliases = (reading.quote, name.plaintiff, name.defendant, name.subject, name.partial)
    for alias in aliases:
        if alias:
            names.setdefault(alias, set()).add(root_id)


def _name_pattern(name: str) -> str:
    return rf"(?<!\w){fuzzy_literal(name, whitespace=True, newline=True)}(?!\w)"


def _named_roots(name: str, names: dict[str, set[str]]) -> set[str]:
    expression = re.compile(_name_pattern(name), re.I)
    return {root for alias, roots in names.items() if expression.search(alias) for root in roots}


def _adjacent_name(prefix: str, names: dict[str, set[str]]) -> str | None:
    """Read a name only when a comma or parenthesis joins it to the locator."""
    known = [
        match
        for alias in names
        if (match := re.search(rf"({_name_pattern(alias)})\s*[,(]\s*$", prefix, re.I))
    ]
    if known:
        return min(known, key=lambda match: match.start()).group(1)
    if match := _NAME_PREFIX.search(prefix):
        name = match.group("name")
        return _SIGNAL.sub("", name, count=1) or None
    return None


def _short_reporter_candidates(
    citation: ShortReporterCitation,
    reporters: dict[tuple[int, str], set[str]],
) -> set[str]:
    locator = citation.locator[-1]
    if not locator.normalizable:
        return set()
    value = locator.get_normalized()
    return reporters.get((value.volume, value.edition), set())


def _attribute(
    citation: ShortCitation,
    names: dict[str, set[str]],
    reporters: dict[tuple[int, str], set[str]],
    prior_root: str | None,
    prefix: str,
) -> ShortCitation:
    if isinstance(citation, IdCitation):
        candidates = passing = {prior_root} if prior_root is not None else set()
        rationale = "Immediately preceding resolved case citation"
    elif isinstance(citation, SupraCitation):
        locator = citation.locator[-1]
        candidates = passing = (
            _named_roots(locator.get_normalized().antecedent, names) if locator.normalizable else set()
        )
        rationale = "Unique preceding case-name match"
    else:
        assert isinstance(citation, ShortReporterCitation)
        candidates = _short_reporter_candidates(citation, reporters)
        if name := _adjacent_name(prefix, names):
            passing = candidates & _named_roots(name, names)
            rationale = "Unique preceding reporter and case-name match"
        else:
            passing = candidates
            rationale = "Unique preceding reporter match"

    root_id = next(iter(passing)) if len(passing) == 1 else None
    if root_id is None:
        rationale = "Multiple matching earlier roots" if passing else "No matching earlier root"
    return citation.record(SUBSTAGE).with_attribution(tuple(sorted(candidates)), rationale, root_id=root_id)


def attribute_short_citations(document: Document) -> Document:
    """Attach unambiguous short reporters, supra, and Id./Ibid. to formed roots."""
    document._ensure_substage_open(SUBSTAGE)
    if ROOTS not in document.substage_runs or DISCOVERY not in document.substage_runs:
        raise ValueError("Form roots and discover short citations before attributing them")
    if document._pending_substages():
        raise ValueError("Complete the pending substage before attributing short citations")

    names: dict[str, set[str]] = {}
    reporters: dict[tuple[int, str], set[str]] = {}
    prior_root: str | None = None
    prior_end = 0
    for start, end, citation in _chronology(document):
        if citation is None:
            prior_root = None
        elif isinstance(citation, FullCitation):
            prior_root = latest(citation.root_id)
            if prior_root is not None:
                _record_name(citation, prior_root, names)
                if isinstance(citation, FullReporterCitation) and citation.locator[-1].normalizable:
                    locator = citation.locator[-1].get_normalized()
                    reporters.setdefault((locator.volume, locator.edition), set()).add(prior_root)
        else:
            prefix = document.text[max(prior_end, start - 160) : start]
            attributed = _attribute(citation, names, reporters, prior_root, prefix)
            prior_root = latest(attributed.root_id)
            document = document.replace_citation(attributed)
        prior_end = max(end, prior_end)
    return document.complete_substage(SUBSTAGE)
