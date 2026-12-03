"""Citation-local evidence from a GovInfo USCOURTS search."""

from __future__ import annotations

import re
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from mellea_lrc.model.citations.docket_lookup import DocketLookupFailure

_PACKAGE_ID = re.compile(r"USCOURTS-([a-z0-9]+)-([a-z0-9_.-]+)", re.IGNORECASE)


class GovInfoLookupFailure(DocketLookupFailure):
    """A GovInfo failure with any explicit provider retry delay."""

    retry_after_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class GovInfoLookupAttempt(BaseModel):
    """One query, its raw pages, retry failures, and any terminal failure."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1)
    pages: tuple[dict[str, JsonValue], ...] = ()
    count: int | None = Field(default=None, ge=0)
    next_offset_marks: tuple[str, ...] = ()
    retry_failures: tuple[GovInfoLookupFailure, ...] = ()
    failure: GovInfoLookupFailure | None = None


class GovInfoLookupCandidate(BaseModel):
    """A pointer to one exact result in the saved GovInfo response pages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt_index: int = Field(ge=0)
    page_index: int = Field(ge=0)
    result_index: int = Field(ge=0)
    package_id: str | None = None
    granule_id: str | None = None
    court_code: str | None = None
    docket_number: str | None = None
    docket_similarity: float = Field(ge=0, le=100)


class GovInfoDocketLookup(BaseModel):
    """One docket root's saved GovInfo query trace and number shortlist."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    attempts: tuple[GovInfoLookupAttempt, ...] = ()
    candidates: tuple[GovInfoLookupCandidate, ...] = ()
    shortlisted_candidate_indices: tuple[int, ...] = ()
    failure: GovInfoLookupFailure | None = None

    @model_validator(mode="after")
    def _validate_references(self) -> Self:
        if bool(self.attempts) == (self.failure is not None):
            raise ValueError("A GovInfo lookup needs query attempts or a preparation failure")
        locations: set[tuple[int, int, int]] = set()
        for candidate in self.candidates:
            if candidate.attempt_index >= len(self.attempts):
                raise ValueError("Candidate points to a missing GovInfo attempt")
            attempt = self.attempts[candidate.attempt_index]
            if candidate.page_index >= len(attempt.pages):
                raise ValueError("Candidate points to a missing GovInfo page")
            results = attempt.pages[candidate.page_index].get("results")
            if not isinstance(results, list) or candidate.result_index >= len(results):
                raise ValueError("Candidate points to a missing GovInfo search result")
            result = results[candidate.result_index]
            if not isinstance(result, dict):
                raise ValueError("Candidate GovInfo result must be an object")
            identifiers = govinfo_candidate_fields(result)
            if identifiers != (
                candidate.package_id,
                candidate.granule_id,
                candidate.court_code,
                candidate.docket_number,
            ):
                raise ValueError("Candidate identifiers must match its raw GovInfo result")
            location = (candidate.attempt_index, candidate.page_index, candidate.result_index)
            if location in locations:
                raise ValueError("A GovInfo result cannot appear twice in the candidate list")
            locations.add(location)
        if tuple(sorted(set(self.shortlisted_candidate_indices))) != self.shortlisted_candidate_indices:
            raise ValueError("Shortlisted candidate indices must be distinct and ordered")
        if any(index < 0 or index >= len(self.candidates) for index in self.shortlisted_candidate_indices):
            raise ValueError("Shortlist points to a missing GovInfo candidate")
        return self


def govinfo_candidate_fields(
    result: dict[str, JsonValue],
) -> tuple[str | None, str | None, str | None, str | None]:
    """Read package, granule, court code, and docket number from one result."""
    package = _result_string(result, "packageId", "package_id")
    granule = _result_string(result, "granuleId", "granule_id")
    case_number = _result_string(result, "caseNumber", "case_number")
    match = _PACKAGE_ID.fullmatch(package) if package else None
    if match is None:
        return package, granule, None, case_number
    court_code, encoded_number = match.groups()
    return package, granule, court_code, case_number or encoded_number.replace("_", ":")


def _result_string(result: dict[str, JsonValue], *keys: str) -> str | None:
    for key in keys:
        value = result.get(key)
        if isinstance(value, str) and value:
            return value
    return None
