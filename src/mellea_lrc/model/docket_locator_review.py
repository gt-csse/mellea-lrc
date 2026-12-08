"""Saved model decisions for source docket sites, including sites not admitted."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from mellea_lrc.model.citations.fields.base import source_quote
from mellea_lrc.model.citations.review import ReviewAttempt
from mellea_lrc.model.span import Span


class DocketLocatorDecision(BaseModel):
    """A structured decision to admit or decline one proposed docket locator."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    is_docket_citation: StrictBool
    locator: str | None
    docket_number: str | None
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_quotes(self) -> Self:
        if not self.reason.strip():
            raise ValueError("A docket locator decision needs a reason")
        quotes = (self.locator, self.docket_number)
        if self.is_docket_citation:
            if any(not value or not value.strip() for value in quotes):
                raise ValueError("An accepted docket locator needs both source quotes")
        elif any(value is not None for value in quotes):
            raise ValueError("A declined docket locator requires null quotes")
        return self

    def validate_quotes(self, locator: str, number: str) -> None:
        """Permit whitespace differences without changing a source token."""
        if self.is_docket_citation and (
            (self.locator or "").split() != locator.split()
            or (self.docket_number or "").split() != number.split()
        ):
            raise ValueError("Copy the complete proposed locator and docket-number portion from the source")


class DocketLocatorReviewResult(BaseModel):
    """A validated decision or a terminal review failure, with repair history."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    decision: DocketLocatorDecision | None = None
    failure_reason: str | None = None
    attempts: tuple[ReviewAttempt, ...] = ()

    @model_validator(mode="after")
    def _validate_outcome(self) -> Self:
        if self.decision is None:
            if self.failure_reason is None or not self.failure_reason.strip():
                raise ValueError("An unsuccessful review needs a failure reason")
        elif self.failure_reason is not None:
            raise ValueError("A successful review cannot have a failure reason")
        return self


class DocketLocatorReview(DocketLocatorReviewResult):
    """The source site and model result for one proposed docket locator."""

    locator_span: Span
    number_span: Span

    @property
    def citation_id(self) -> str:
        return f"docket:{self.locator_span.start}:{self.locator_span.end}"

    @property
    def accepted(self) -> bool:
        return self.decision is not None and self.decision.is_docket_citation

    def validate_source(self, source: str) -> None:
        """Check both source spans and recheck grounding on checkpoint load."""
        locator = source_quote(source, self.locator_span)
        number = source_quote(source, self.number_span)
        if not (
            self.locator_span.start <= self.number_span.start < self.number_span.end <= self.locator_span.end
        ):
            raise ValueError("Docket review number must be inside its locator span")
        if self.decision is not None:
            self.decision.validate_quotes(locator, number)
