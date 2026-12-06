"""Structured responses and saved outcomes for reporter follow-up review."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from mellea_lrc.model.citations.judgments import MatchResult
from mellea_lrc.model.citations.review import FieldReview as ReporterFieldReview
from mellea_lrc.model.citations.review import FieldReviewAction as ReporterFieldAction
from mellea_lrc.model.citations.review import NameReview as ReporterNameReview
from mellea_lrc.model.citations.review import ReviewAttempt as ReporterReviewAttempt

UNIQUE_REVIEW = "validate_roots_citation_identity.lookup_reporter_roots.review_unique_llm"
AMBIGUOUS_REVIEW = "validate_roots_citation_identity.lookup_reporter_roots.review_ambiguous_llm"


class ReporterReviewDecision(BaseModel):
    """Choose a saved candidate and assess the current or corrected filing fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selected_candidate_index: StrictInt | None
    case_name: ReporterNameReview
    court: ReporterFieldReview
    date: ReporterFieldReview
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_selection(self) -> Self:
        if self.selected_candidate_index is not None and self.selected_candidate_index < 0:
            raise ValueError("Select a nonnegative saved candidate index")
        if self.selected_candidate_index is None and any(
            field.result is not MatchResult.UNAVAILABLE for field in (self.case_name, self.court, self.date)
        ):
            raise ValueError("Use unavailable for every field when no candidate is selected")
        return self


class ReporterReviewResult(BaseModel):
    """An accepted response or terminal failure with any model attempts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: ReporterReviewDecision | None = None
    failure_reason: str | None = Field(default=None, min_length=1)
    attempts: tuple[ReporterReviewAttempt, ...] = ()

    @model_validator(mode="after")
    def _validate_outcome(self) -> Self:
        if (self.decision is None) == (self.failure_reason is None):
            raise ValueError("Review must contain exactly one decision or failure reason")
        return self


class ReporterModelReview(ReporterReviewResult):
    """The model review outcome recorded at its citation-local node."""

    node_id: str
