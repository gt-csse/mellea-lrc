"""Citation-local evidence and decisions from other documents' citation text."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from mellea_lrc.model.span import Span


class BodySource(str, Enum):
    COURTLISTENER_OPINION = "courtlistener_opinion"
    COURTLISTENER_RECAP = "courtlistener_recap"
    GOVINFO_OPINION = "govinfo_opinion"


_BODY_STAGE = "validate_roots_citation_identity.corroborate_locator_bodies"
BODY_SUBSTAGES = {
    BodySource.COURTLISTENER_OPINION: f"{_BODY_STAGE}.retrieve_courtlistener_opinions",
    BodySource.COURTLISTENER_RECAP: f"{_BODY_STAGE}.retrieve_courtlistener_filings",
    BodySource.GOVINFO_OPINION: f"{_BODY_STAGE}.retrieve_govinfo_opinions",
}


class BodyEvidenceFailure(BaseModel):
    """A search or body fetch that did not supply reviewable text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    failure_type: str = Field(min_length=1)
    message: str = Field(min_length=1)
    item_id: str | None = None
    status_code: int | None = None
    retry_after_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class BodySearchAttempt(BaseModel):
    """A provider query and its complete JSON search pages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1)
    pages: tuple[dict[str, JsonValue], ...] = ()
    failure: BodyEvidenceFailure | None = None
    retry_failures: tuple[BodyEvidenceFailure, ...] = ()


class BodyEvidence(BaseModel):
    """Exact source excerpt around a possible citation in another document.

    The excerpt is sufficient to resume review without fetching the document
    again. ``source_offset`` maps it to the fetched body; ``body_sha256`` and
    provider IDs identify the version that supplied it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    body_id: str = Field(min_length=1)
    parent_id: str | None = None
    url: str | None = None
    issued_on: date | None = None
    date_basis: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    body_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    excerpt: str = Field(min_length=1)
    source_offset: int = Field(ge=0)
    anchor_kind: Literal["locator", "case_name"]
    anchor_span: Span

    @model_validator(mode="after")
    def _validate_excerpt(self) -> Self:
        if self.anchor_span.start == self.anchor_span.end or self.anchor_span.end > len(self.excerpt):
            raise ValueError("Body anchor span must lie inside the saved excerpt")
        if not self.excerpt[self.anchor_span.start : self.anchor_span.end].strip():
            raise ValueError("Body anchor match cannot be blank")
        return self


class BodySearch(BaseModel):
    """One provider substage's search, fetch outcomes, and reviewable excerpts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    source: BodySource
    retrospective_date: date | None
    attempts: tuple[BodySearchAttempt, ...] = ()
    discovery_pages: tuple[dict[str, JsonValue], ...] = ()
    evidence: tuple[BodyEvidence, ...] = ()
    failures: tuple[BodyEvidenceFailure, ...] = ()

    @model_validator(mode="after")
    def _validate_cutoff(self) -> Self:
        if any(item.anchor_kind != "locator" for item in self.evidence):
            raise ValueError("Locator body search needs locator-anchored evidence")
        if self.retrospective_date is not None and any(
            item.issued_on is None or item.issued_on > self.retrospective_date for item in self.evidence
        ):
            raise ValueError("Body evidence must be dated on or before the retrospective cutoff")
        return self
