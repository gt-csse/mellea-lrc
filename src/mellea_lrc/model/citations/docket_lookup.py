"""Citation-local evidence from a CourtListener docket search."""

from __future__ import annotations

from typing import Literal, Self, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

DocketSearchSource: TypeAlias = Literal["d", "o"]


def record_identifier(result: dict[str, JsonValue], source_type: DocketSearchSource) -> str | None:
    """Read the identifier used by this search endpoint."""
    keys = ("docket_id", "docketId", "id") if source_type == "d" else ("cluster_id", "clusterId", "id")
    for key in keys:
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
    return None


def record_docket_number(result: dict[str, JsonValue]) -> str | None:
    """Keep the docket number as written by CourtListener."""
    for key in ("docketNumber", "docket_number"):
        value = result.get(key)
        if isinstance(value, str):
            return value
    return None


class DocketLookupFailure(BaseModel):
    """A retained search failure, including the available upstream detail."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    failure_type: str = Field(min_length=1)
    message: str = Field(min_length=1)
    upstream_status_code: int | None = None
    retry_after_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    url: str | None = None
    upstream_detail: JsonValue = None


class DocketLookupAttempt(BaseModel):
    """One search query, every returned page, and any eventual failure.

    The page dictionaries retain the full CourtListener JSON, including fields
    this pipeline does not currently interpret. A failure after pagination
    leaves preceding pages available for audit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_type: DocketSearchSource
    query: str = Field(min_length=1)
    pages: tuple[dict[str, JsonValue], ...] = ()
    retry_failures: tuple[DocketLookupFailure, ...] = ()
    failure: DocketLookupFailure | None = None


class DocketLookupCandidate(BaseModel):
    """A lightweight pointer into one saved search page.

    The three indices identify the exact raw result, even when CourtListener
    provides no record ID. The similarity is a 0-100 docket-number score and
    is evidence for the substage's shortlist, not a case-identity verdict.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_type: DocketSearchSource
    record_id: str | None = Field(default=None, min_length=1)
    attempt_index: int = Field(ge=0)
    page_index: int = Field(ge=0)
    result_index: int = Field(ge=0)
    docket_number: str | None = None
    docket_similarity: float = Field(ge=0, le=100)


class DocketLookup(BaseModel):
    """One root's complete search trace and its docket-number shortlist."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    attempts: tuple[DocketLookupAttempt, ...] = ()
    candidates: tuple[DocketLookupCandidate, ...] = ()
    shortlisted_candidate_indices: tuple[int, ...] = ()
    failure: DocketLookupFailure | None = None

    @model_validator(mode="after")
    def _validate_references(self) -> Self:
        if bool(self.attempts) == (self.failure is not None):
            raise ValueError("A docket lookup needs query attempts or a preparation failure")
        locations: set[tuple[int, int, int]] = set()
        for candidate in self.candidates:
            if candidate.attempt_index >= len(self.attempts):
                raise ValueError("Candidate points to a missing search attempt")
            attempt = self.attempts[candidate.attempt_index]
            if candidate.source_type != attempt.source_type:
                raise ValueError("Candidate source type must match its search attempt")
            if candidate.page_index >= len(attempt.pages):
                raise ValueError("Candidate points to a missing search page")
            results = attempt.pages[candidate.page_index].get("results")
            if not isinstance(results, list) or candidate.result_index >= len(results):
                raise ValueError("Candidate points to a missing search result")
            raw_result = results[candidate.result_index]
            if not isinstance(raw_result, dict):
                raise ValueError("Candidate search result must be an object")
            if candidate.record_id != record_identifier(raw_result, candidate.source_type):
                raise ValueError("Candidate record ID must match its raw search result")
            if candidate.docket_number != record_docket_number(raw_result):
                raise ValueError("Candidate docket number must match its raw search result")
            location = (candidate.attempt_index, candidate.page_index, candidate.result_index)
            if location in locations:
                raise ValueError("A search result cannot appear twice in the candidate list")
            locations.add(location)
        if tuple(sorted(set(self.shortlisted_candidate_indices))) != self.shortlisted_candidate_indices:
            raise ValueError("Shortlisted candidate indices must be distinct and ordered")
        if any(index < 0 or index >= len(self.candidates) for index in self.shortlisted_candidate_indices):
            raise ValueError("Shortlist points to a missing lookup candidate")
        return self
