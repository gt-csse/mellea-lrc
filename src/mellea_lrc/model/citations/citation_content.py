"""Filing propositions and page evidence bound to occurrence histories."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mellea_lrc.matching.review_grounding import quote_matches
from mellea_lrc.model.citations.reporter_page_resolution import (
    OpinionPageReference,
    ReporterCitationPageResolution,
    ReporterPageResolutionOutcome,
)
from mellea_lrc.model.citations.review import ReviewAttempt
from mellea_lrc.model.span import Span

PROPOSITION_READING = "validate_all_citation_content.prepare_citation_evidence.read_propositions"
CONTENT_EVIDENCE = "validate_all_citation_content.prepare_citation_evidence.prepare_evidence"
CONTEXT_BEFORE = 1400
CONTEXT_AFTER = 700


class PropositionDecision(BaseModel):
    """Copy the filing's attributed use as one or more contiguous quotations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    quotes: tuple[str, ...]
    reason: str

    @model_validator(mode="after")
    def _validate_decision(self) -> Self:
        if not self.reason.strip() or any(not quote.strip() for quote in self.quotes):
            raise ValueError("Every proposition quote and its reason must be nonempty")
        return self


class PropositionResult(BaseModel):
    """An accepted decision or the final failed validation and its attempts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: PropositionDecision | None = None
    attempts: tuple[ReviewAttempt, ...] = ()
    failure_reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_result(self) -> Self:
        if (self.decision is None) == (self.failure_reason is None):
            raise ValueError("Proposition reading requires a decision or failure")
        return self


class GroundedProposition(BaseModel):
    """A verbatim passage with character offsets in the filing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    quote: str
    span: Span

    @model_validator(mode="after")
    def _validate_quote(self) -> Self:
        if not self.quote.strip() or self.span.end - self.span.start != len(self.quote):
            raise ValueError("A proposition needs a nonempty quote matching its span length")
        return self


class ReporterCitationProposition(PropositionResult):
    """The source window, grounded passages and page resolution for this use."""

    node_id: str
    resolution_index: int = Field(ge=0)
    source_window: Span
    passages: tuple[GroundedProposition, ...] = ()

    @model_validator(mode="after")
    def _validate_passages(self) -> Self:
        quotes = self.decision.quotes if self.decision is not None else ()
        if len(quotes) != len(self.passages):
            raise ValueError("Every accepted proposition needs one grounded source passage")
        if len({passage.span for passage in self.passages}) != len(self.passages):
            raise ValueError("Use each proposition passage only once")
        for quote, passage in zip(quotes, self.passages, strict=True):
            if not (
                self.source_window.start <= passage.span.start < passage.span.end <= self.source_window.end
                and any(
                    match.span() == (0, len(passage.quote)) for match in quote_matches(quote, passage.quote)
                )
            ):
                raise ValueError("Proposition quote must match a passage in its source window")
        return self

    def validate_source(self, source: str, occurrence: Span) -> None:
        expected = Span(
            max(0, occurrence.start - CONTEXT_BEFORE), min(len(source), occurrence.end + CONTEXT_AFTER)
        )
        if self.source_window != expected:
            raise ValueError("Proposition window must surround its citation occurrence")
        for passage in self.passages:
            if source[passage.span.start : passage.span.end] != passage.quote:
                raise ValueError("Proposition passage differs from its filing source span")
            if quote_matches(passage.quote, source[occurrence.start : occurrence.end]):
                raise ValueError("The citation locator alone cannot serve as its proposition")


class ContentEvidenceOutcome(StrEnum):
    READY = "ready"
    NO_PINCITE = "no_pincite"
    NO_PROPOSITION = "no_proposition"
    READING_FAILED = "reading_failed"
    MISSING_PAGES = "missing_pages"
    AMBIGUOUS_PAGES = "ambiguous_pages"
    UNNORMALIZABLE = "unnormalizable"
    RANGE_TOO_LARGE = "range_too_large"


class ReporterCitationContentEvidence(BaseModel):
    """Reference the existing page candidates and their confirmed source pages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    root_id: str
    resolution_index: int = Field(ge=0)
    proposition_index: int | None = Field(ge=0)
    pages: tuple[OpinionPageReference, ...]
    outcome: ContentEvidenceOutcome


def confirmed_pages(resolution: ReporterCitationPageResolution) -> tuple[OpinionPageReference, ...]:
    """Keep the single confirmed source for each page that already has one."""
    return tuple(
        page.candidates[0]
        for page in resolution.pages
        if len(page.candidates) == 1 and page.candidates[0].pagination_confirmed
    )


def classify_content_evidence(
    resolution: ReporterCitationPageResolution, proposition: ReporterCitationProposition | None
) -> ContentEvidenceOutcome:
    if proposition is not None and proposition.decision is not None and not proposition.passages:
        return ContentEvidenceOutcome.NO_PROPOSITION
    if resolution.outcome is ReporterPageResolutionOutcome.NO_PIN:
        return ContentEvidenceOutcome.NO_PINCITE
    if proposition is None or proposition.decision is None:
        return ContentEvidenceOutcome.READING_FAILED
    return {
        ReporterPageResolutionOutcome.RESOLVED: ContentEvidenceOutcome.READY,
        ReporterPageResolutionOutcome.UNLOCATED: ContentEvidenceOutcome.MISSING_PAGES,
        ReporterPageResolutionOutcome.AMBIGUOUS: ContentEvidenceOutcome.AMBIGUOUS_PAGES,
        ReporterPageResolutionOutcome.UNNORMALIZABLE: ContentEvidenceOutcome.UNNORMALIZABLE,
        ReporterPageResolutionOutcome.RANGE_TOO_LARGE: ContentEvidenceOutcome.RANGE_TOO_LARGE,
    }[resolution.outcome]
