"""Apply accepted citation corrections to append-only field histories."""

from __future__ import annotations

from typing import TypeVar

from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.full import FullCitation
from mellea_lrc.model.citations.review import FieldReview, FieldReviewAction, NameReview
from mellea_lrc.model.span import Span

_Citation = TypeVar("_Citation", bound=FullCitation)


def apply_review_readings(
    source: str,
    citation: _Citation,
    corrections: dict[str, Span],
    *,
    case_name: NameReview,
    court: FieldReview,
    date: FieldReview,
) -> _Citation:
    for field, assessment in (("case_name", case_name), ("court", court), ("date", date)):
        if assessment.action is FieldReviewAction.NOT_STATED:
            citation = getattr(citation, f"with_{field}_not_stated")()
    prior_name = current_reading(citation.case_name)
    name_span = corrections.get("case_name") or (prior_name.span if prior_name is not None else None)
    normalized = case_name.normalized
    if (
        name_span is not None
        and normalized is not None
        and (
            "case_name" in corrections
            or prior_name is None
            or not prior_name.normalizable
            or prior_name.get_normalized() != normalized
        )
    ):
        citation = citation.with_case_name(source, name_span, normalized=normalized)
    if (court_span := corrections.get("court")) is not None:
        citation = citation.with_court(source, court_span)
    if (date_span := corrections.get("date")) is not None:
        citation = citation.with_date(source, date_span)
    return citation
