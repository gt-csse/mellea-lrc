"""Occurrence-specific pinpoint resolution against a saved root opinion index."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mellea_lrc.matching.literal_to_regex import fuzzy_literal
from mellea_lrc.model.citations.fields.pin_cite import PinCiteKind
from mellea_lrc.model.citations.reporter_opinion import CourtListenerId
from mellea_lrc.model.citations.reporter_pages import OpinionPage

RESOLVE_REPORTER_PAGES = "validate_all_citation_content.prepare_citation_evidence.resolve_pages"
MAX_PINPOINT_LABELS = 10_000


class ReporterPageResolutionOutcome(StrEnum):
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    UNLOCATED = "unlocated"
    NO_PIN = "no_pin"
    UNNORMALIZABLE = "unnormalizable"
    RANGE_TOO_LARGE = "range_too_large"


class OpinionPageReference(BaseModel):
    """The exact writing and page index stored on the reporter root."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    opinion_id: CourtListenerId
    page_index: int = Field(ge=0)
    pagination_confirmed: bool


class ReporterPageCandidates(BaseModel):
    """All indexed writings that could contain one requested page label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_index: int = Field(ge=0)
    label: int = Field(gt=0)
    kind: PinCiteKind
    candidates: tuple[OpinionPageReference, ...]

    @model_validator(mode="after")
    def _valid_candidates(self) -> Self:
        keys = {(item.opinion_id, item.page_index) for item in self.candidates}
        if len(keys) != len(self.candidates):
            raise ValueError("Duplicate opinion-page candidate")
        return self


class ReporterCitationPageResolution(BaseModel):
    """Bind the occurrence to its root index and original reading histories."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    root_id: str
    page_index_node_id: str
    locator_citation_id: str
    locator_reading_index: int = Field(ge=0)
    pin_citation_id: str | None
    pin_reading_index: int | None = Field(ge=0)
    outcome: ReporterPageResolutionOutcome
    pages: tuple[ReporterPageCandidates, ...] = ()
    reason: str

    @model_validator(mode="after")
    def _valid_resolution(self) -> Self:
        if (self.pin_citation_id is None) != (self.pin_reading_index is None):
            raise ValueError("A pinpoint source needs both citation ID and absolute reading index")
        if not self.reason.strip():
            raise ValueError("Page resolution needs a reason")
        if self.pages:
            expected = classify_page_candidates(self.pages)
            if self.outcome is not expected:
                raise ValueError("Page resolution outcome must reflect its candidate coverage")
        elif self.outcome not in {
            ReporterPageResolutionOutcome.NO_PIN,
            ReporterPageResolutionOutcome.UNNORMALIZABLE,
            ReporterPageResolutionOutcome.RANGE_TOO_LARGE,
        }:
            raise ValueError("A page resolution with normalized targets needs their candidate lists")
        if (self.pin_citation_id is None) != (self.outcome is ReporterPageResolutionOutcome.NO_PIN):
            raise ValueError("Only a missing pinpoint can have an empty source pointer")
        return self


def classify_page_candidates(pages: tuple[ReporterPageCandidates, ...]) -> ReporterPageResolutionOutcome:
    if any(not page.candidates for page in pages):
        return ReporterPageResolutionOutcome.UNLOCATED
    if all(len(page.candidates) == 1 and page.candidates[0].pagination_confirmed for page in pages):
        return ReporterPageResolutionOutcome.RESOLVED
    return ReporterPageResolutionOutcome.AMBIGUOUS


def match_indexed_page(
    page: OpinionPage,
    *,
    label: int | str,
    kind: PinCiteKind,
    volume: int,
    edition: str,
) -> bool | None:
    """Return confirmed, unconfirmed, or excluded for one saved page marker."""
    if (page.kind is not None and page.kind != kind) or page.label.lstrip("*¶").strip() != str(label):
        return None
    if page.volume is not None and page.volume != volume:
        return None
    edition_pattern = fuzzy_literal(edition, whitespace=True, newline=True)
    if page.edition is not None and not re.fullmatch(edition_pattern, page.edition, re.I):
        return None
    return page.kind == kind and page.volume is not None and page.edition is not None
