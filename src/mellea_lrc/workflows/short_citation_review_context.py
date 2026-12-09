"""Read the filing bounds and available roots for short-citation review."""

from __future__ import annotations

import re
from dataclasses import dataclass

from mellea_lrc.extraction.discover_short_citations import _short_reporters
from mellea_lrc.matching.review_grounding import quote_matches
from mellea_lrc.model.citations import (
    FullCitation,
    IdCitation,
    ReferenceCitation,
    ShortReporterCitation,
    SupraCitation,
)
from mellea_lrc.model.citations.review import FieldReviewAction
from mellea_lrc.model.citations.short import ShortCitation
from mellea_lrc.model.citations.short_review import ShortCitationDecision
from mellea_lrc.model.span import Span
from mellea_lrc.parsing.markers import ID_MARKER
from mellea_lrc.parsing.pin_cite import reference_pin_after
from mellea_lrc.parsing.supra import supra_readings

_JOIN = re.compile(r"\s*[,(]\s*\Z")


def _name_window(source: str, citation: ShortCitation, left: int) -> Span | None:
    site = citation.site_span
    if isinstance(citation, ReferenceCitation):
        return citation.locator[0].span
    if isinstance(citation, SupraCitation):
        readings = supra_readings(source[site.start : site.end])
        if readings:
            start, end = readings[0].antecedent_span
            return Span(site.start + start, site.start + end)
    if isinstance(citation, ShortReporterCitation):
        start = min(site.start, max(left, site.start - 160))
        if join := _JOIN.search(source[start : site.start]):
            if join.start() > 0:
                return Span(start, start + join.start())
    return None


def _pin_window(source: str, citation: ShortCitation, right: int) -> Span | None:
    site = citation.site_span
    stop = max(site.end, min(right, site.end + 100))
    if isinstance(citation, ShortReporterCitation):
        return next(
            (
                Span(site.start + pin.start, site.start + pin.end)
                for location, pin in _short_reporters(source[site.start : stop])
                if location.start == 0 and pin is not None
            ),
            None,
        )
    if isinstance(citation, SupraCitation):
        readings = supra_readings(source[site.start : stop])
        if readings and readings[0].span[0] == 0 and (pin := readings[0].pin_span):
            return Span(site.start + pin[0], site.start + pin[1])
        return None
    if isinstance(citation, IdCitation):
        marker = re.match(ID_MARKER, source[site.start : stop], re.I)
        if marker is None:
            return None
        start = site.start + marker.end()
    else:
        start = citation.locator[0].span.end
    pin = reference_pin_after(source, start, stop)
    return Span(*pin) if pin is not None else None


@dataclass(frozen=True, slots=True)
class ShortCitationReviewContext:
    """Bounded filing text and stable indices for roots available to the model."""

    citation: ShortCitation
    source: str
    candidates: tuple[FullCitation, ...]
    preceding_site: str | None
    case_name_window: Span | None
    pin_cite_window: Span | None

    @classmethod
    def from_source(
        cls,
        source: str,
        citation: ShortCitation,
        candidates: tuple[FullCitation, ...],
        *,
        left: int,
        right: int,
        preceding_site: str | None,
    ) -> ShortCitationReviewContext:
        return cls(
            citation,
            source,
            candidates,
            preceding_site,
            _name_window(source, citation, left),
            _pin_window(source, citation, right),
        )

    @property
    def candidate_root_ids(self) -> tuple[str, ...]:
        return tuple(candidate.id for candidate in self.candidates)

    def quote(self, span: Span | None) -> str:
        return self.source[span.start : span.end] if span is not None else ""

    def validate_decision(self, decision: ShortCitationDecision) -> dict[str, Span]:
        if decision.root_index is not None and decision.root_index >= len(self.candidates):
            raise ValueError("Select an available root index or return null")
        corrections = {}
        for field in ("case_name", "pin_cite"):
            correction = getattr(decision, field)
            if correction.action is FieldReviewAction.KEEP:
                continue
            window = getattr(self, f"{field}_window")
            if field == "case_name" and isinstance(self.citation, IdCitation):
                raise ValueError("Id./Ibid. has no written case-name field")
            if correction.action is FieldReviewAction.NOT_STATED:
                required = field == "pin_cite" or isinstance(
                    self.citation, (ReferenceCitation, SupraCitation)
                )
                if required and window is not None:
                    raise ValueError(f"The {field} window contains a written reading")
                continue
            if window is None:
                raise ValueError(f"No filing window is available for a {field} replacement")
            text = self.quote(window)
            matches = quote_matches(correction.quote or "", text)
            match = next(
                (
                    match
                    for match in reversed(matches)
                    if match.end() == len(text.rstrip()) and (field != "pin_cite" or match.start() == 0)
                ),
                None,
            )
            if match is None:
                raise ValueError(f"Copy the complete written {field} from its allowed filing window")
            corrections[field] = Span(window.start + match.start(), window.start + match.end())
        return corrections
