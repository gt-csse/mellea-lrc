"""CourtListener records saved for exact reporter-root evidence."""

from __future__ import annotations

from enum import Enum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mellea_lrc.courtlistener.citation_lookup_models import CourtListenerCitationLookup
from mellea_lrc.courtlistener.docket_models import CourtListenerDocket

REPORTER_LOOKUP_CANDIDATE_LIMIT = 20


class ReporterExactLookupOutcome(str, Enum):
    """The retrieval outcome before any identity comparison."""

    UNNORMALIZABLE = "unnormalizable"
    NOT_FOUND = "not_found"
    UNIQUE = "unique"
    AMBIGUOUS = "ambiguous"

    @classmethod
    def from_candidate_count(cls, count: int) -> Self:
        if count == 0:
            return cls.NOT_FOUND
        if count == 1:
            return cls.UNIQUE
        return cls.AMBIGUOUS


class ReporterExactLookupQuery(BaseModel):
    """Normalized reporter locator sent to CourtListener."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    volume: int = Field(gt=0)
    edition: str
    page: str


class ReporterExactLookup(BaseModel):
    """The query and normalized response, with its citation-local decision node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    outcome: ReporterExactLookupOutcome
    query: ReporterExactLookupQuery | None = None
    response: CourtListenerCitationLookup | None = None

    @model_validator(mode="after")
    def _validate_result(self) -> Self:
        if self.outcome is ReporterExactLookupOutcome.UNNORMALIZABLE:
            if self.query is not None or self.response is not None:
                raise ValueError("An unnormalizable locator cannot have a lookup response")
            return self
        if self.query is None or self.response is None:
            raise ValueError("A reporter lookup requires its query and response")
        if self.response.status not in {200, 300, 400, 404}:
            raise ValueError("A provider failure cannot be recorded as a lookup outcome")
        expected = ReporterExactLookupOutcome.from_candidate_count(len(self.response.clusters))
        if self.outcome is not expected:
            raise ValueError("Lookup outcome must reflect the returned candidate count")
        return self


class ReporterExactDocket(BaseModel):
    """Linked docket evidence for the sole candidate in an exact lookup."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    docket_id: str = Field(min_length=1)
    response: CourtListenerDocket | None

    @model_validator(mode="after")
    def _validate_response(self) -> Self:
        if self.response is not None and self.response.docket_id != self.docket_id:
            raise ValueError("Reporter docket evidence must match the requested docket ID")
        return self


class ReporterExactCandidateDocket(ReporterExactDocket):
    """Linked docket evidence for an indexed candidate in an ambiguous lookup."""

    candidate_index: int = Field(ge=0)


class ReporterExactAmbiguityOutcome(str, Enum):
    """Facts about a saved multi-candidate rule check, separate from routing."""

    UNIQUE_RULE_MATCH = "unique_rule_match"
    NO_UNIQUE_RULE_MATCH = "no_unique_rule_match"
    CANDIDATE_LIMIT_EXCEEDED = "candidate_limit_exceeded"


class ReporterExactAmbiguityResolution(BaseModel):
    """Explicit result of assessing every bounded exact-lookup candidate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    outcome: ReporterExactAmbiguityOutcome
    passing_candidate_indices: tuple[int, ...] = ()
    selected_candidate_index: int | None = None

    @model_validator(mode="after")
    def _validate_selection(self) -> Self:
        if tuple(sorted(set(self.passing_candidate_indices))) != self.passing_candidate_indices:
            raise ValueError("Passing candidate indices must be distinct and ordered")
        if any(index < 0 for index in self.passing_candidate_indices):
            raise ValueError("Passing candidate indices must be nonnegative")
        if self.outcome is ReporterExactAmbiguityOutcome.UNIQUE_RULE_MATCH:
            if (
                len(self.passing_candidate_indices) != 1
                or self.selected_candidate_index != self.passing_candidate_indices[0]
            ):
                raise ValueError("A unique rule match must select its sole passing candidate")
        elif self.selected_candidate_index is not None:
            raise ValueError("Only a unique rule match selects a candidate")
        if (
            self.outcome is ReporterExactAmbiguityOutcome.NO_UNIQUE_RULE_MATCH
            and len(self.passing_candidate_indices) == 1
        ):
            raise ValueError("One passing candidate must be admitted as a unique rule match")
        if (
            self.outcome is ReporterExactAmbiguityOutcome.CANDIDATE_LIMIT_EXCEEDED
            and self.passing_candidate_indices
        ):
            raise ValueError("An unassessed large candidate set cannot report passing candidates")
        return self
