"""Structured responses and saved outcomes for reporter follow-up review."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from mellea_lrc.model.citations.fields.case_name import CaseName, CaseNameKind
from mellea_lrc.model.citations.judgments import MatchResult

UNIQUE_REVIEW = "validate_roots_citation_identity.lookup_reporter_roots.review_unique_llm"
AMBIGUOUS_REVIEW = "validate_roots_citation_identity.lookup_reporter_roots.review_ambiguous_llm"


class ReporterFieldAction(StrEnum):
    KEEP = "keep"
    REPLACE = "replace"
    NOT_STATED = "not_stated"


class ReporterFieldReview(BaseModel):
    """One field rereading and comparison against a selected record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: ReporterFieldAction
    quote: str | None
    result: MatchResult
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_action(self) -> Self:
        if self.action is ReporterFieldAction.REPLACE:
            if self.quote is None or not self.quote.strip():
                raise ValueError("A replacement requires a nonempty filing quote")
        elif self.quote is not None:
            raise ValueError("keep and not_stated require quote=null")
        if self.action is ReporterFieldAction.NOT_STATED and self.result is not MatchResult.UNAVAILABLE:
            raise ValueError("A not_stated field requires result=unavailable")
        return self


class ReporterNameReview(ReporterFieldReview):
    """A case name reading includes the structured form of its filing quote."""

    normalized: CaseName | None

    @model_validator(mode="after")
    def _validate_normalization(self) -> Self:
        if self.normalized is not None and (
            self.action is ReporterFieldAction.NOT_STATED or self.normalized.kind is CaseNameKind.NOT_STATED
        ):
            raise ValueError("Case-name normalization requires a written case name")
        return self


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


class ReporterReviewAttempt(BaseModel):
    """A model output and the failed requirements returned during review."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    output: str
    failures: tuple[str, ...] = ()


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
