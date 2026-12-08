"""Project only eligible locator excerpts and validate citation rereadings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import islice, zip_longest

from mellea_lrc.matching.review_grounding import quote_matches, validate_name_normalization
from mellea_lrc.model.citation_windows import after, before
from mellea_lrc.model.citations import FullCitationVariant, FullDocketCitation
from mellea_lrc.model.citations.body_evidence import (
    BodyCitationTreatment,
    BodyCorroborationDecision,
    BodyEvidence,
    BodySearch,
    BodySource,
    compare_presence,
)
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.judgments import IdentityVerdict, MatchResult
from mellea_lrc.model.document import Document
from mellea_lrc.model.span import Span

_FIELDS = ("locator", "case_name", "court", "date")
_MAX_EXCERPTS_PER_SOURCE = 6
_YEAR = re.compile(r"(?<!\d)(?:1[6-9]|20|21)\d{2}(?!\d)")


@dataclass(frozen=True, slots=True)
class BodyReviewEvidence:
    source: BodySource
    index: int
    excerpt: BodyEvidence


@dataclass(frozen=True, slots=True)
class GroundedBodyReview:
    quote_span: Span | None
    context_span: Span | None
    corrections: dict[str, Span]


@dataclass(frozen=True, slots=True)
class BodyReviewContext:
    """A root's bounded filing windows and its already eligible excerpts."""

    root: FullCitationVariant
    name_window: tuple[str, int]
    following_window: tuple[str, int]
    locator_window: tuple[str, int]
    current: dict[str, str | None]
    evidence: tuple[BodyReviewEvidence, ...]

    @classmethod
    def from_document(cls, document: Document, root: FullCitationVariant) -> BodyReviewContext:
        span = root.locator_span
        number = root.locator[-1].number_span if isinstance(root, FullDocketCitation) else span
        readings = {
            field: reading.quote if (reading := current_reading(getattr(root, field))) is not None else None
            for field in _FIELDS[1:]
        }
        if (court := current_reading(root.court)) is not None and court.quote is None and court.normalizable:
            normalized = court.get_normalized()
            readings["court"] = f"Inferred court {normalized.id} ({normalized.name})"
        return cls(
            root=root,
            name_window=before(document, root, 400),
            following_window=after(document, root, 220),
            locator_window=(document.text[span.start : span.end], span.start),
            current={"locator": document.text[number.start : number.end], **readings},
            evidence=tuple(item for search in root.body_searches for item in _excerpts(search)),
        )

    def validate_decision(self, decision: BodyCorroborationDecision) -> GroundedBodyReview:
        if decision.source is None:
            return GroundedBodyReview(None, None, {})
        evidence = next(
            (
                item.excerpt
                for item in self.evidence
                if item.source is decision.source and item.index == decision.evidence_index
            ),
            None,
        )
        if evidence is None:
            raise ValueError("Select an index from the supplied source excerpts")
        if (error := compare_presence(decision)) is not None:
            raise ValueError(error)

        citation = _citation_span(evidence, decision.citation_quote or "")
        context = _context_span(evidence.excerpt, citation, decision)
        filing, party, comparisons = decision.filing, decision.third_party, decision.comparisons
        assert filing is not None and party is not None and comparisons is not None
        citation_text = evidence.excerpt[citation.start : citation.end]
        for field in _FIELDS:
            value = getattr(party, field)
            if value is None:
                continue
            matches = quote_matches(value, citation_text)
            if not matches:
                raise ValueError(f"Copy the third-party {field} from the selected citation quote")
            if field == "locator" and not any(
                evidence.anchor_span.overlaps(
                    Span(citation.start + match.start(), citation.start + match.end())
                )
                for match in matches
            ):
                raise ValueError("The third-party locator must be the anchored identifier")

        docket = isinstance(self.root, FullDocketCitation)
        verdict = decision.identity_verdict
        if verdict is IdentityVerdict.PARTIALLY_CORROBORATED and not docket:
            raise ValueError("Qualified case-level corroboration applies only to docket citations")
        if verdict is IdentityVerdict.CORRECT_IDENTITY:
            if docket and comparisons.date.result is not MatchResult.MATCH:
                raise ValueError("An unqualified docket judgment requires the cited decision date")
            filing_years, body_years = (_YEAR.findall(value or "") for value in (filing.date, party.date))
            if len(filing_years) == len(body_years) == 1 and filing_years != body_years:
                raise ValueError("Different written decision years cannot support unqualified identity")

        corrections: dict[str, Span] = {}
        grounded_name = self.current["case_name"] if filing.case_name is not None else None
        for field in _FIELDS:
            proposed = getattr(filing, field)
            if proposed is None or proposed == self.current[field]:
                continue
            window, offset = self._window(field)
            matches = quote_matches(proposed, window)
            if not matches:
                raise ValueError(f"Copy the corrected {field} from its allowed filing window")
            match = matches[-1] if field == "case_name" else matches[0]
            if field == "locator" and not any(character.isdecimal() for character in match.group()):
                raise ValueError("A docket locator must contain its written number")
            if field == "case_name":
                grounded_name = match.group()
            corrections[field] = Span(offset + match.start(), offset + match.end())
        validate_name_normalization(grounded_name, filing.normalized_case_name)
        return GroundedBodyReview(citation, context, corrections)

    def _window(self, field: str) -> tuple[str, int]:
        if field == "locator":
            if not isinstance(self.root, FullDocketCitation):
                raise ValueError("The written reporter locator is fixed")
            return self.locator_window
        return self.name_window if field == "case_name" else self.following_window


def _excerpts(search: BodySearch) -> tuple[BodyReviewEvidence, ...]:
    """Prefer different bodies while preserving their absolute saved indices."""
    by_body: dict[str, list[BodyReviewEvidence]] = {}
    for index, entry in enumerate(search.evidence):
        by_body.setdefault(entry.body_id, []).append(BodyReviewEvidence(search.source, index, entry))
    candidates = (item for group in zip_longest(*by_body.values()) for item in group if item is not None)
    return tuple(islice(candidates, _MAX_EXCERPTS_PER_SOURCE))


def _citation_span(evidence: BodyEvidence, quote: str) -> Span:
    anchor = evidence.anchor_span
    for match in quote_matches(quote, evidence.excerpt):
        if match.start() <= anchor.start and anchor.end <= match.end():
            return Span(*match.span())
    raise ValueError("Copy the whole citation from the selected excerpt, including the locator anchor")


def _context_span(excerpt: str, citation: Span, decision: BodyCorroborationDecision) -> Span | None:
    if decision.context_quote is None:
        return None
    for match in quote_matches(decision.context_quote, excerpt):
        if (
            decision.treatment is not BodyCitationTreatment.EXPLICITLY_DISPUTES
            or match.start() < citation.start
            or match.end() > citation.end
        ):
            return Span(*match.span())
    raise ValueError("Copy the surrounding discussion from the selected excerpt")
