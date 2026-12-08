"""Attribute written short-form citations to roots using filing evidence."""

from mellea_lrc.extraction.discover_short_citations import SUBSTAGE as DISCOVERY
from mellea_lrc.extraction.form_roots import SUBSTAGE as ROOTS
from mellea_lrc.extraction.reference_citations import reference_aliases, reference_roots
from mellea_lrc.extraction.short_citation_names import adjacent_name, named_roots
from mellea_lrc.model.citation_chronology import citation_chronology
from mellea_lrc.model.citations import (
    FullCitation,
    FullReporterCitation,
    IdCitation,
    ReferenceCitation,
    ShortReporterCitation,
    SupraCitation,
)
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.history import latest
from mellea_lrc.model.citations.short import ShortCitation
from mellea_lrc.model.document import Document
from mellea_lrc.model.span import Span
from mellea_lrc.parsing.supra import supra_readings

SUBSTAGE = "attribute_short_citations"


def _record_name(citation: FullCitation, root_id: str, names: dict[str, set[str]]) -> None:
    reading = current_reading(citation.case_name)
    if reading is None or not reading.normalizable:
        return
    name = reading.get_normalized()
    aliases = (reading.quote, name.plaintiff, name.defendant, name.subject, name.partial)
    for alias in aliases:
        if alias:
            names.setdefault(alias, set()).add(root_id)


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
    all_names: dict[str, set[str]],
    reporters: dict[tuple[int, str], set[str]],
    prior_root: str | None,
    source: str,
    prefix_start: int,
) -> ShortCitation:
    case_span = None
    if isinstance(citation, IdCitation):
        candidates = passing = {prior_root} if prior_root is not None else set()
        rationale = "Immediately preceding resolved case citation"
    elif isinstance(citation, SupraCitation):
        locator = citation.locator[-1]
        candidates = passing = (
            named_roots(locator.get_normalized().antecedent, names) if locator.normalizable else set()
        )
        if locator.normalizable:
            (reading,) = supra_readings(locator.quote)
            start, end = reading.antecedent_span
            case_span = Span(locator.span.start + start, locator.span.start + end)
        rationale = "Unique preceding case-name match"
    elif isinstance(citation, ReferenceCitation):
        reading = current_reading(citation.case_name)
        candidates = passing = reference_roots(reading.quote, all_names) if reading is not None else set()
        rationale = "Unique case-name match in the filing"
    else:
        assert isinstance(citation, ShortReporterCitation)
        candidates = _short_reporter_candidates(citation, reporters)
        prefix = source[prefix_start : citation.site_span.start]
        if case_span := adjacent_name(prefix, prefix_start, names):
            passing = candidates & named_roots(source[case_span.start : case_span.end], names)
            rationale = "Unique preceding reporter and case-name match"
        else:
            passing = candidates
            rationale = "Unique preceding reporter match"

    root_id = next(iter(passing)) if len(passing) == 1 else None
    if root_id is None:
        if isinstance(citation, ReferenceCitation):
            rationale = (
                "Multiple case-name matches in the filing" if passing else "No case-name match in the filing"
            )
        else:
            rationale = "Multiple matching earlier roots" if passing else "No matching earlier root"
    citation = citation.record(SUBSTAGE)
    if case_span is not None and not citation.case_name:
        citation = citation.with_case_name(source, case_span)
    return citation.with_attribution(tuple(sorted(candidates)), rationale, root_id=root_id)


def attribute_short_citations(document: Document) -> Document:
    """Attach unambiguous written short forms to formed roots."""
    document._ensure_substage_open(SUBSTAGE)
    if ROOTS not in document.substage_runs or DISCOVERY not in document.substage_runs:
        raise ValueError("Form roots and discover short citations before attributing them")
    if document._pending_substages():
        raise ValueError("Complete the pending substage before attributing short citations")

    names: dict[str, set[str]] = {}
    all_names = reference_aliases(document)
    reporters: dict[tuple[int, str], set[str]] = {}
    seen_roots: set[str] = set()
    prior_root: str | None = None
    prior_end = 0
    for start, end, citation in citation_chronology(document.text, document.citations):
        if citation is None:
            prior_root = None
        elif isinstance(citation, FullCitation):
            prior_root = latest(citation.root_id)
            if prior_root is not None:
                seen_roots.add(prior_root)
                _record_name(citation, prior_root, names)
                if isinstance(citation, FullReporterCitation) and citation.locator[-1].normalizable:
                    locator = citation.locator[-1].get_normalized()
                    reporters.setdefault((locator.volume, locator.edition), set()).add(prior_root)
        else:
            attributed = _attribute(
                citation,
                names,
                all_names,
                reporters,
                prior_root if prior_root in seen_roots else None,
                document.text,
                max(prior_end, start - 160),
            )
            prior_root = latest(attributed.root_id)
            document = document.replace_citation(attributed)
        prior_end = max(end, prior_end)
    return document.complete_substage(SUBSTAGE)
