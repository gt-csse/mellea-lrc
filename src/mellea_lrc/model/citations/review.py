"""Shared structured field proposals and review-attempt records."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mellea_lrc.model.citations.fields.case_name import CaseName, CaseNameKind
from mellea_lrc.model.citations.judgments import MatchResult


class FieldReviewAction(StrEnum):
    KEEP = "keep"
    REPLACE = "replace"
    NOT_STATED = "not_stated"


class FieldReview(BaseModel):
    """One field rereading and comparison against a selected record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: FieldReviewAction
    quote: str | None
    result: MatchResult
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_action(self) -> Self:
        if self.action is FieldReviewAction.REPLACE:
            if self.quote is None or not self.quote.strip():
                raise ValueError("A replacement requires a nonempty filing quote")
        elif self.quote is not None:
            raise ValueError("keep and not_stated require quote=null")
        if self.action is FieldReviewAction.NOT_STATED and self.result is not MatchResult.UNAVAILABLE:
            raise ValueError("A not_stated field requires result=unavailable")
        return self


class NameReview(FieldReview):
    """A case name reading includes the structured form of its filing quote."""

    normalized: CaseName | None

    @model_validator(mode="after")
    def _validate_normalization(self) -> Self:
        if self.normalized is not None and (
            self.action is FieldReviewAction.NOT_STATED or self.normalized.kind is CaseNameKind.NOT_STATED
        ):
            raise ValueError("Case-name normalization requires a written case name")
        return self


class ReviewAttempt(BaseModel):
    """A model output and the failed requirements returned during review."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    output: str
    failures: tuple[str, ...] = ()
