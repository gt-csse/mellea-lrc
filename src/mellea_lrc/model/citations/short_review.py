"""Structured short-citation decisions and their source-bound review records."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from mellea_lrc.model.citations.review import FieldReviewAction, ReviewAttempt
from mellea_lrc.model.span import Span

REVIEW_SHORT_CITATIONS = "review_short_citations"


class ShortFieldCorrection(BaseModel):
    """Reread a written short-citation field."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: FieldReviewAction
    quote: str | None

    @model_validator(mode="after")
    def _validate_action(self) -> Self:
        if self.action is FieldReviewAction.REPLACE:
            if not self.quote or not self.quote.strip():
                raise ValueError("Replace requires a nonempty quote from the filing")
        elif self.quote is not None:
            raise ValueError("Keep and not_stated require quote=null")
        return self


class ShortCitationDecision(BaseModel):
    """Choose a saved root, leave the reference unresolved, or reject the site."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_citation: StrictBool
    root_index: StrictInt | None = Field(ge=0)
    case_name: ShortFieldCorrection
    pin_cite: ShortFieldCorrection
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_rejection(self) -> Self:
        if not self.reason.strip():
            raise ValueError("Explain the short-citation decision")
        if not self.is_citation and (
            self.root_index is not None
            or self.case_name.action is not FieldReviewAction.KEEP
            or self.pin_cite.action is not FieldReviewAction.KEEP
        ):
            raise ValueError("A rejected site cannot attach or change citation fields")
        return self


class ShortCitationReviewResult(BaseModel):
    """An accepted decision or exhausted review and its original attempts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: ShortCitationDecision | None = None
    failure_reason: str | None = Field(default=None, min_length=1)
    attempts: tuple[ReviewAttempt, ...] = ()

    @model_validator(mode="after")
    def _validate_outcome(self) -> Self:
        if (self.decision is None) == (self.failure_reason is None):
            raise ValueError("Short review needs exactly one decision or failure")
        return self


class ShortCitationReview(ShortCitationReviewResult):
    """Candidate indexes and filing windows bound to a decision node."""

    node_id: str
    candidate_root_ids: tuple[str, ...]
    case_name_window: Span | None
    pin_cite_window: Span | None

    @model_validator(mode="after")
    def _validate_candidates(self) -> Self:
        if len(set(self.candidate_root_ids)) != len(self.candidate_root_ids):
            raise ValueError("Short review candidates must be unique")
        if (
            self.decision is not None
            and (index := self.decision.root_index) is not None
            and index >= len(self.candidate_root_ids)
        ):
            raise ValueError("Select an available short-citation root index or null")
        return self
