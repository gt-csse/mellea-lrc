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
