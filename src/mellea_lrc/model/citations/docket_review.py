"""Structured and replayable identity reviews of docket evidence."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from mellea_lrc.model.citations.judgments import MatchResult
from mellea_lrc.model.citations.review import FieldReview, FieldReviewAction, NameReview, ReviewAttempt

COURTLISTENER_REVIEW = "validate_roots_citation_identity.lookup_docket_roots.review_courtlistener_dockets_llm"
GOVINFO_REVIEW = "validate_roots_citation_identity.lookup_docket_roots.review_govinfo_dockets_llm"


class DocketReviewDecision(BaseModel):
    """Select a saved candidate and compare the four filing fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selected_candidate_index: StrictInt | None
    docket_number: FieldReview
    case_name: NameReview
    court: FieldReview
    date: FieldReview
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_selection(self) -> Self:
        if self.docket_number.action is FieldReviewAction.NOT_STATED:
            raise ValueError("A docket citation keeps a written number")
        if self.selected_candidate_index is not None and self.selected_candidate_index < 0:
            raise ValueError("Select a nonnegative saved candidate index")
        if self.selected_candidate_index is None and any(
            field.result is not MatchResult.UNAVAILABLE
            for field in (self.docket_number, self.case_name, self.court, self.date)
        ):
            raise ValueError("Use unavailable for every field when no docket candidate is selected")
        return self


class DocketReviewSkip(StrEnum):
    NO_CANDIDATES = "no_candidates"
    INCOMPLETE_SEARCH = "incomplete_search"


class DocketReviewResult(BaseModel):
    """Keep review failures distinct from missing candidates and model abstention."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: DocketReviewDecision | None = None
    failure_reason: str | None = Field(default=None, min_length=1)
    skip: DocketReviewSkip | None = None
    attempts: tuple[ReviewAttempt, ...] = ()

    @model_validator(mode="after")
    def _validate_outcome(self) -> Self:
        if sum(value is not None for value in (self.decision, self.failure_reason, self.skip)) != 1:
            raise ValueError("Docket review requires exactly one decision, failure, or skip reason")
        if self.skip is not None and self.attempts:
            raise ValueError("A skipped docket review has no model attempts")
        return self


class DocketModelReview(DocketReviewResult):
    """A review outcome at a provider-specific docket root decision node."""

    node_id: str
