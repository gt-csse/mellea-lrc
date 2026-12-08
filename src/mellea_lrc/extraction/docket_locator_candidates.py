"""Propose bounded, unclaimed docket sites for optional model review."""

from __future__ import annotations

import re
from dataclasses import dataclass

from mellea_lrc.model.citations import FullReporterCitation
from mellea_lrc.model.citations.fields.docket import DOCKET_ENTRY_PATTERN
from mellea_lrc.model.document import Document
from mellea_lrc.model.span import Span
from mellea_lrc.parsing.dockets import DOCKET_PREFIX_PATTERN

MAX_DOCKET_CANDIDATES = 64
_CONTEXT_CHARS = 170
_MAX_LOCATOR_CHARS = 120

# A labelled number may have several components, such as "19 Civ. 8034".
# The final component must contain a digit so trailing prose is not included.
_IDENTIFIER = r"[A-Za-z0-9][A-Za-z0-9:/\\-]{0,31}(?:\.[A-Za-z0-9:/\\-]{1,16}){0,2}"
_NUMBER = (
    rf"(?:{_IDENTIFIER}[^\S\r\n]+|[A-Za-z]{{1,8}}\.[^\S\r\n]+){{0,4}}(?=[A-Za-z0-9.:/\\-]*\d){_IDENTIFIER}"
)
_LABELLED = re.compile(rf"{DOCKET_PREFIX_PATTERN}(?P<number>{_NUMBER})(?![A-Za-z0-9:/\\-])", re.I)
_BARE = re.compile(r"(?<![A-Za-z0-9:/\\-])[A-Za-z0-9][A-Za-z0-9:/\\-]{1,45}(?![A-Za-z0-9:/\\-])")
_COMPOUND = re.compile(
    r"(?<![A-Za-z0-9:/\\-])[A-Za-z0-9]{1,16}(?:[:/\\-][^\S\r\n]*[A-Za-z0-9]{1,16}){2,5}(?![A-Za-z0-9:/\\-])"
)
_CASE_CUE = re.compile(r"\bv\.\s|\bin\s+re\b", re.I)
_BARE_JOIN = re.compile(r"[^\x00A-Za-z0-9]{0,20}\Z")


@dataclass(frozen=True, slots=True)
class DocketLocatorCandidate:
    """An unmodified source window and exact locator and number spans."""

    locator_span: Span
    number_span: Span
    locator: str
    docket_number: str
    context: str

    @property
    def citation_id(self) -> str:
        return f"docket:{self.locator_span.start}:{self.locator_span.end}"


def docket_locator_candidates(document: Document) -> tuple[DocketLocatorCandidate, ...]:
    """Propose labelled, reporter-adjacent, and citation-shaped docket sites."""
    source = document.text
    masked = list(source)
    excluded = (
        *(citation.site_span for citation in document.citations),
        *(Span(*entry.span()) for entry in DOCKET_ENTRY_PATTERN.finditer(source)),
    )
    for span in excluded:
        masked[span.start : span.end] = "\0" * (span.end - span.start)
    text = "".join(masked)
    sites = [(Span(*match.span()), Span(*match.span("number"))) for match in _LABELLED.finditer(text)]
    sites.extend((span, span) for span in _bare_sites(document, text))

    # Earlier windows win if two heuristics propose overlapping text.
    candidates: list[DocketLocatorCandidate] = []
    for locator, number in sorted(
        sites, key=lambda spans: (spans[0].start, spans[1].start == spans[0].start)
    ):
        if locator.end - locator.start > _MAX_LOCATOR_CHARS:
            continue
        if candidates and candidates[-1].locator_span.overlaps(locator):
            continue
        left = max(0, locator.start - _CONTEXT_CHARS)
        right = locator.end + _CONTEXT_CHARS
        candidates.append(
            DocketLocatorCandidate(
                locator,
                number,
                source[locator.start : locator.end],
                source[number.start : number.end],
                source[left:right],
            )
        )
        if len(candidates) == MAX_DOCKET_CANDIDATES:
            break
    return tuple(candidates)


def _bare_sites(document: Document, text: str) -> list[Span]:
    sites = []
    for citation in document.full_locators:
        if not isinstance(citation, FullReporterCitation):
            continue
        reporter = citation.locator_span
        for match in _BARE.finditer(text, max(0, reporter.start - 80), reporter.start):
            start, end = match.span()
            token = match.group()
            before = text[max(0, start - 80) : start].rstrip()
            previous_end = before.rfind("\0")
            if (
                _BARE_JOIN.fullmatch(text[end : reporter.start])
                and any(char.isdigit() for char in token)
                and any(char in ":/\\-" for char in token)
                and (not before or not before[-1].isalnum())
                and (previous_end < 0 or not _BARE_JOIN.fullmatch(before[previous_end + 1 :]))
            ):
                sites.append(Span(start, end))

    for match in _COMPOUND.finditer(text):
        start, end = match.span()
        if not any(char.isdigit() for char in match.group()):
            continue
        if not _CASE_CUE.search(text[max(0, start - 130) : start]):
            continue
        following = text[end : end + 70]
        opening = following.find("(")
        if 0 <= opening <= 35 and ")" in following[opening:]:
            sites.append(Span(start, end))
    return sites
