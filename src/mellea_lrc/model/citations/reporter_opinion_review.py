"""Model selections bound to an occurrence's saved reporter page candidates."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from mellea_lrc.model.citations.reporter_page_resolution import (
    OpinionPageReference,
    ReporterCitationPageResolution,
    ReporterPageResolutionOutcome,
)
from mellea_lrc.model.citations.review import ReviewAttempt

SELECT_REPORTER_OPINIONS = "validate_all_citation_content.prepare_citation_evidence.select_opinions_llm"


def ambiguous_page_indices(resolution: ReporterCitationPageResolution) -> tuple[int, ...]:
    """Return only pages needing a selection in an ambiguous resolution."""
    if resolution.outcome is not ReporterPageResolutionOutcome.AMBIGUOUS:
        return ()
    return tuple(
        index
        for index, page in enumerate(resolution.pages)
        if len(page.candidates) != 1 or not page.candidates[0].pagination_confirmed
    )


class ReporterOpinionPageChoice(BaseModel):
    """The original requested page index and a saved candidate, if selected."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    page_index: StrictInt = Field(ge=0)
    candidate_index: StrictInt | None = Field(ge=0)


class ReporterCitationOpinionDecision(BaseModel):
    """Select a representative for each ambiguous page, with a reason."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    choices: tuple[ReporterOpinionPageChoice, ...] = Field(min_length=1)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_choices(self) -> Self:
        if not self.reason.strip():
            raise ValueError("An opinion choice needs a reason")
        if len({choice.page_index for choice in self.choices}) != len(self.choices):
            raise ValueError("A requested page can have only one choice")
        return self

    def validate_resolution(self, resolution: ReporterCitationPageResolution) -> None:
        indices = ambiguous_page_indices(resolution)
        if {choice.page_index for choice in self.choices} != set(indices):
            raise ValueError(f"Supply one choice for each ambiguous page_index: {list(indices)}")
        for choice in self.choices:
            count = len(resolution.pages[choice.page_index].candidates)
            if choice.candidate_index is not None and choice.candidate_index >= count:
                raise ValueError(
                    f"page_index {choice.page_index} requires a candidate_index from 0 to {count - 1} or null"
                )


class ReporterCitationOpinionResult(BaseModel):
    """A decision or a terminal review failure, with its repair attempts."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    decision: ReporterCitationOpinionDecision | None = None
    failure_reason: str | None = None
    attempts: tuple[ReviewAttempt, ...] = ()

    @model_validator(mode="after")
    def _validate_outcome(self) -> Self:
        if self.decision is None:
            if self.failure_reason is None or not self.failure_reason.strip():
                raise ValueError("A failed opinion review needs a reason")
        elif self.failure_reason is not None:
            raise ValueError("Store an opinion decision or a failure")
        return self


class ReporterCitationOpinionReview(ReporterCitationOpinionResult):
    """The occurrence node and exact earlier resolution used by the model."""

    node_id: str
    resolution_index: int = Field(ge=0)


def selected_reporter_pages(
    resolution: ReporterCitationPageResolution, decision: ReporterCitationOpinionDecision | None = None
) -> tuple[OpinionPageReference | None, ...]:
    """Read representative pages without changing the indexed pagination status."""
    selections = [
        page.candidates[0] if len(page.candidates) == 1 and page.candidates[0].pagination_confirmed else None
        for page in resolution.pages
    ]
    if decision is not None:
        for choice in decision.choices:
            page = resolution.pages[choice.page_index]
            selections[choice.page_index] = (
                page.candidates[choice.candidate_index] if choice.candidate_index is not None else None
            )
    return tuple(selections)
