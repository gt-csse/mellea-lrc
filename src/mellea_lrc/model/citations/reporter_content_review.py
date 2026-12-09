"""Structured content review and source-derived reporter location assessments."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mellea_lrc.model.citations.citation_content import ContentEvidenceOutcome, GroundedProposition
from mellea_lrc.model.citations.fields.pin_cite import PinCiteTarget
from mellea_lrc.model.citations.reporter_opinion import CourtListenerId
from mellea_lrc.model.citations.review import ReviewAttempt

_STAGE = "validate_all_citation_content.review_citation_content"
REVIEW_CITED_PAGES = f"{_STAGE}.review_cited_pages_llm"
REVIEW_FULL_OPINIONS = f"{_STAGE}.review_full_opinions_llm"
JUDGE_CITATION_CONTENT = f"{_STAGE}.judge_citation_content"

REVIEWABLE_EVIDENCE = frozenset(
    {
        ContentEvidenceOutcome.READY,
        ContentEvidenceOutcome.AMBIGUOUS_PAGES,
        ContentEvidenceOutcome.MISSING_PAGES,
    }
)
SKIP_CONTENT_JUDGMENT = frozenset({ContentEvidenceOutcome.NO_PINCITE, ContentEvidenceOutcome.NO_PROPOSITION})


class OpinionReviewScope(StrEnum):
    CITED_PAGES = "cited_pages"
    FULL_OPINION = "full_opinion"

    @property
    def substage(self) -> str:
        return REVIEW_CITED_PAGES if self is OpinionReviewScope.CITED_PAGES else REVIEW_FULL_OPINIONS


class OpinionSupportResult(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"


class OpinionEvidenceQuote(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    opinion_id: CourtListenerId
    quote: str = Field(min_length=1, max_length=1200)

    @model_validator(mode="after")
    def _validate_quote(self) -> Self:
        if not self.quote.strip():
            raise ValueError("An opinion evidence quote must contain source text")
        return self


class ReporterSupportDecision(BaseModel):
    """The model's semantic assessment before the program locates its quotes."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    result: OpinionSupportResult
    evidence: tuple[OpinionEvidenceQuote, ...] = Field(max_length=3)
    reason: str

    @model_validator(mode="after")
    def _validate_decision(self) -> Self:
        if not self.reason.strip():
            raise ValueError("Support review requires a reason")
        if (
            self.result in {OpinionSupportResult.SUPPORTED, OpinionSupportResult.CONTRADICTED}
            and not self.evidence
        ):
            raise ValueError("Support or contradiction requires quoted opinion evidence")
        return self


class ReporterSupportResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: ReporterSupportDecision | None = None
    failure_reason: str | None = Field(default=None, min_length=1)
    attempts: tuple[ReviewAttempt, ...] = ()

    @model_validator(mode="after")
    def _validate_result(self) -> Self:
        if (self.decision is None) == (self.failure_reason is None):
            raise ValueError("A content review must retain a decision or failure")
        return self


class GroundedOpinionPassage(GroundedProposition):
    """An exact source quote in the reviewed root's indexed opinion."""

    opinion_id: CourtListenerId


class CitationPageAssessment(BaseModel):
    """Locations recovered from source markers, alongside the support result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pagination_available: bool = False
    correct_page: bool | None = None
    found_pages: tuple[PinCiteTarget, ...] = ()

    @model_validator(mode="after")
    def _validate_location(self) -> Self:
        if (self.correct_page is not None or self.found_pages) and not self.pagination_available:
            raise ValueError("A known location requires saved reporter pagination")
        if self.correct_page is not None and not self.found_pages:
            raise ValueError("A page judgment needs a grounded source location")
        return self


class ReporterCitationSupportReview(ReporterSupportResult):
    node_id: str
    evidence_index: int = Field(ge=0)
    selection_index: int | None = Field(ge=0)
    scope: OpinionReviewScope
    passages: tuple[GroundedOpinionPassage, ...] = ()
    page_assessment: CitationPageAssessment = Field(default_factory=CitationPageAssessment)

    @model_validator(mode="after")
    def _validate_record(self) -> Self:
        if self.decision is None:
            if self.passages or self.page_assessment != CitationPageAssessment():
                raise ValueError("A failed review cannot retain accepted source evidence")
        elif len(self.decision.evidence) != len(self.passages):
            raise ValueError("Each accepted opinion quote needs a grounded passage")
        return self


class ReporterPinpointVerdict(StrEnum):
    """Content judgments retain the scorer's established labels."""

    CORRECT_PINCITE = "CORRECT_PINCITE"
    WRONG_PINCITE = "WRONG_PINCITE"
    UNDETERMINED = "UNDETERMINED"


class ReporterCitationContentJudgment(BaseModel):
    """Content support and the accuracy of its written location."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    evidence_index: int = Field(ge=0)
    review_index: int | None = Field(ge=0)
    verdict: ReporterPinpointVerdict
    page_assessment: CitationPageAssessment
    reason: str = Field(min_length=1)


def select_support_review(
    reviews: tuple[ReporterCitationSupportReview, ...], evidence_index: int
) -> int | None:
    """Prefer full-text findings while retaining earlier affirmative evidence."""
    available = [
        (i, review)
        for i, review in enumerate(reviews)
        if review.evidence_index == evidence_index and review.decision is not None
    ]
    return next(
        (
            i
            for i, _ in sorted(
                available,
                key=lambda entry: (
                    entry[1].decision.result is not OpinionSupportResult.UNAVAILABLE,
                    entry[1].scope is OpinionReviewScope.FULL_OPINION,
                    entry[0],
                ),
                reverse=True,
            )
        ),
        None,
    )


def support_verdict(review: ReporterCitationSupportReview | None, complete: bool) -> ReporterPinpointVerdict:
    if review is None or review.decision is None:
        return ReporterPinpointVerdict.UNDETERMINED
    result = review.decision.result
    if result is OpinionSupportResult.SUPPORTED:
        return ReporterPinpointVerdict.CORRECT_PINCITE
    if review.scope is OpinionReviewScope.FULL_OPINION and (
        result is OpinionSupportResult.CONTRADICTED or (result is OpinionSupportResult.NOT_FOUND and complete)
    ):
        return ReporterPinpointVerdict.WRONG_PINCITE
    return ReporterPinpointVerdict.UNDETERMINED
