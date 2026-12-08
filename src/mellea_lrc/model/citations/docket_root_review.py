"""Saved review of potentially equivalent docket roots."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from mellea_lrc.model.citations.review import ReviewAttempt

SUBSTAGE = "reassign_docket_roots"


class DocketRootPartition(BaseModel):
    """Group candidate indices by cited case, including singleton groups."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    groups: tuple[tuple[StrictInt, ...], ...] = Field(min_length=1)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_groups(self) -> Self:
        indices = tuple(index for group in self.groups for index in group)
        if any(not group for group in self.groups):
            raise ValueError("Docket root groups cannot be empty")
        if any(index < 0 for index in indices) or len(set(indices)) != len(indices):
            raise ValueError("Candidate indices must be distinct and nonnegative")
        return self

    def validate_candidate_count(self, count: int) -> None:
        indices = {index for group in self.groups for index in group}
        if indices != set(range(count)):
            raise ValueError(f"Partition all candidate indices from 0 through {count - 1}")


class DocketRootReviewResult(BaseModel):
    """An accepted partition or a failed review with its attempts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: DocketRootPartition | None = None
    failure_reason: str | None = Field(default=None, min_length=1)
    attempts: tuple[ReviewAttempt, ...] = ()

    @model_validator(mode="after")
    def _validate_outcome(self) -> Self:
        if (self.decision is None) == (self.failure_reason is None):
            raise ValueError("Store a docket partition or a review failure")
        return self


class DocketRootReview(DocketRootReviewResult):
    """The history node and source-order candidate IDs for a review."""

    node_id: str
    candidate_ids: tuple[str, ...] = Field(min_length=2)

    def root_changes(self) -> dict[str, str]:
        """Map each merged root to its group's earliest source candidate."""
        if self.decision is None:
            return {}
        changes = {}
        for group in self.decision.groups:
            winner = min(group)
            changes.update(
                {self.candidate_ids[index]: self.candidate_ids[winner] for index in group if index != winner}
            )
        return changes

    @model_validator(mode="after")
    def _validate_candidates(self) -> Self:
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError("Docket root review candidate IDs must be distinct")
        if self.decision is not None:
            self.decision.validate_candidate_count(len(self.candidate_ids))
        return self
