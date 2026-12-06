"""Bounded filing windows and saved docket candidates for identity review."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal, TypeAlias

from pydantic import JsonValue

from mellea_lrc.matching.review_grounding import quote_matches, validate_name_normalization
from mellea_lrc.model.citation_windows import after, before
from mellea_lrc.model.citations.docket_lookup import DocketLookup
from mellea_lrc.model.citations.docket_review import DocketReviewDecision
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.fields.court import Court
from mellea_lrc.model.citations.fields.date import normalize_date
from mellea_lrc.model.citations.full_docket import FullDocketCitation
from mellea_lrc.model.citations.govinfo_lookup import GovInfoDocketLookup
from mellea_lrc.model.citations.judgments import MatchResult
from mellea_lrc.model.citations.review import FieldReviewAction
from mellea_lrc.model.document import Document
from mellea_lrc.model.span import Span
from mellea_lrc.workflows.retrieve_reporter_root_evidence import candidate_court_id

DocketReviewProvider: TypeAlias = Literal["courtlistener", "govinfo"]
DOCKET_REVIEW_FIELDS = ("docket_number", "case_name", "court", "date")
_FILING_YEAR = re.compile(r"(?:^|:)\s*(\d{2})-[A-Za-z]{1,4}-\d")


@dataclass(frozen=True, slots=True)
class DocketReviewCandidate:
    """An absolute shortlist index and compact metadata from its saved record."""

    candidate_index: int
    docket_number: str | None
    case_name: str | None
    court: str | None
    court_id: str | None
    date_value: str | None
    date_kind: Literal["case_initiation", "opinion_filing", "filing_year_hint"]
    record_id: str | None
    docket_similarity: float
    party_names: tuple[str, ...] = ()
    government_authors: tuple[str, ...] = ()
    snippet: str | None = None

    @property
    def court_name(self) -> str | None:
        court_id = candidate_court_id(self.court_id, self.court)
        return Court.from_id(court_id).name if court_id else None


@dataclass(frozen=True, slots=True)
class DocketReviewContext:
    """Only the filing windows and provider shortlist available to this review."""

    provider: DocketReviewProvider
    root: FullDocketCitation
    number_window: tuple[str, int]
    name_window: tuple[str, int]
    following_window: tuple[str, int]
    candidates: tuple[DocketReviewCandidate, ...]
    search_incomplete: bool

    @classmethod
    def from_document(
        cls, document: Document, root: FullDocketCitation, provider: DocketReviewProvider
    ) -> DocketReviewContext:
        first = root.locator[0]
        number_start = first.number_span.start
        lookup = root.docket_lookup if provider == "courtlistener" else root.govinfo_docket_lookup
        if lookup is None:
            raise ValueError(f"{provider} review requires saved docket evidence")
        candidates = (
            _courtlistener_candidates(lookup)
            if isinstance(lookup, DocketLookup)
            else _govinfo_candidates(lookup)
        )
        return cls(
            provider=provider,
            root=root,
            number_window=(document.text[number_start : first.span.end], number_start),
            name_window=before(document, root, 300),
            following_window=after(document, root, 240),
            candidates=candidates,
            search_incomplete=lookup.failure is not None
            or any(attempt.failure for attempt in lookup.attempts),
        )

    def validate_decision(self, decision: DocketReviewDecision) -> dict[str, Span]:
        """Match grounded replacements and check the evidence for each comparison."""
        choice = decision.selected_candidate_index
        candidate = next((item for item in self.candidates if choice == item.candidate_index), None)
        if choice is not None and candidate is None:
            raise ValueError("Select an absolute candidate index from the saved shortlist or return null")
        corrections: dict[str, Span] = {}
        for field in DOCKET_REVIEW_FIELDS:
            assessment = getattr(decision, field)
            reading = None if field == "docket_number" else current_reading(getattr(self.root, field))
            has_filing = assessment.action is FieldReviewAction.KEEP and (
                field == "docket_number" or reading is not None
            )
            written = reading.quote if reading is not None and has_filing else None
            if assessment.action is FieldReviewAction.REPLACE:
                window, offset = {
                    "docket_number": self.number_window,
                    "case_name": self.name_window,
                    "court": self.following_window,
                    "date": self.following_window,
                }[field]
                matches = quote_matches(assessment.quote or "", window)
                if not matches:
                    raise ValueError(f"Copy the {field} replacement from its allowed filing window")
                match = matches[-1] if field == "case_name" else matches[0]
                written = match.group()
                if field == "docket_number" and not any(character.isdecimal() for character in written):
                    raise ValueError("A docket-number replacement must include the written number")
                corrections[field] = Span(offset + match.start(), offset + match.end())
                has_filing = True
            if field == "case_name":
                validate_name_normalization(written, decision.case_name.normalized)
            if field == "date" and candidate is not None:
                result = _date_result(written, candidate)
                if assessment.result is not result:
                    raise ValueError(
                        f"Use {result.value} for date based on the saved {candidate.date_kind} evidence"
                    )
                continue
            availability = {
                "docket_number": bool(candidate and candidate.docket_number),
                "case_name": bool(candidate and (candidate.case_name or candidate.party_names)),
                "court": bool(
                    candidate and (candidate.court or candidate.court_id or candidate.government_authors)
                ),
            }
            both_have_evidence = has_filing and availability.get(field, False)
            if both_have_evidence and assessment.result is MatchResult.UNAVAILABLE:
                raise ValueError(
                    f"{field} and the selected record both have evidence; judge match or mismatch"
                )
            if not both_have_evidence and assessment.result is not MatchResult.UNAVAILABLE:
                raise ValueError(f"Use unavailable for {field} when either side lacks evidence")
        return corrections


def _raw_result(page: dict[str, JsonValue], result_index: int) -> dict[str, JsonValue]:
    rows = page.get("results")
    if (
        not isinstance(rows, list)
        or not 0 <= result_index < len(rows)
        or not isinstance(rows[result_index], dict)
    ):
        raise ValueError("Docket candidate needs its exact saved result")
    return rows[result_index]


def _text(row: dict[str, JsonValue], *keys: str, limit: int = 260) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:limit]
    return None


def _names(raw: JsonValue, *, limit: int) -> tuple[str, ...]:
    if isinstance(raw, str):
        return (raw[:160],) if raw.strip() else ()
    if not isinstance(raw, list):
        return ()
    names: list[str] = []
    for entry in raw:
        name = _text(entry, "name", "partyName", limit=160) if isinstance(entry, dict) else entry
        if isinstance(name, str) and name.strip():
            names.append(name.strip()[:160])
        if len(names) == limit:
            break
    return tuple(names)


def _courtlistener_candidates(lookup: DocketLookup) -> tuple[DocketReviewCandidate, ...]:
    selected = []
    for index in lookup.shortlisted_candidate_indices:
        pointer = lookup.candidates[index]
        attempt = lookup.attempts[pointer.attempt_index]
        raw = _raw_result(attempt.pages[pointer.page_index], pointer.result_index)
        selected.append(
            DocketReviewCandidate(
                candidate_index=index,
                docket_number=pointer.docket_number,
                case_name=_text(raw, "caseNameFull", "case_name_full", "caseName", "case_name"),
                court=_text(raw, "court", limit=160),
                court_id=_text(raw, "court_id", "courtId", limit=100),
                date_value=_text(raw, "dateFiled", "date_filed", limit=40),
                date_kind="case_initiation" if pointer.source_type == "d" else "opinion_filing",
                record_id=pointer.record_id,
                docket_similarity=pointer.docket_similarity,
                party_names=_names(raw.get("parties") or raw.get("party"), limit=12),
                snippet=_text(raw, "snippet", limit=240),
            )
        )
    return tuple(selected)


def _govinfo_candidates(lookup: GovInfoDocketLookup) -> tuple[DocketReviewCandidate, ...]:
    selected = []
    for index in lookup.shortlisted_candidate_indices:
        pointer = lookup.candidates[index]
        attempt = lookup.attempts[pointer.attempt_index]
        raw = _raw_result(attempt.pages[pointer.page_index], pointer.result_index)
        year = _FILING_YEAR.search(pointer.docket_number or "")
        selected.append(
            DocketReviewCandidate(
                candidate_index=index,
                docket_number=pointer.docket_number,
                case_name=_text(raw, "title"),
                court=None,
                court_id=pointer.court_code,
                date_value=year.group(1) if year else None,
                date_kind="filing_year_hint",
                record_id=pointer.package_id,
                docket_similarity=pointer.docket_similarity,
                government_authors=_names(raw.get("governmentAuthor"), limit=3),
            )
        )
    return tuple(selected)


def _date_result(written: str | None, candidate: DocketReviewCandidate) -> MatchResult:
    if written is None or candidate.date_value is None:
        return MatchResult.UNAVAILABLE
    try:
        cited = normalize_date(written)
    except ValueError:
        return MatchResult.UNAVAILABLE
    if candidate.date_kind == "filing_year_hint":
        # A two-digit docket year supplies a hint when the nearest century is unambiguous.
        year = cited.year // 100 * 100 + int(candidate.date_value)
        years = sorted((year - 100, year, year + 100), key=lambda value: abs(value - cited.year))
        if abs(years[0] - cited.year) == abs(years[1] - cited.year):
            return MatchResult.UNAVAILABLE
        agrees = cited.year >= years[0]
    else:
        try:
            filed = date.fromisoformat(candidate.date_value[:10])
        except ValueError:
            if len(candidate.date_value) == 4 and candidate.date_value.isdecimal():
                filed_parts = (int(candidate.date_value),)
            else:
                return MatchResult.UNAVAILABLE
        else:
            filed_parts = (filed.year, filed.month, filed.day)
        cited_parts = tuple(part for part in (cited.year, cited.month, cited.day) if part is not None)
        precision = min(len(filed_parts), len(cited_parts))
        filed_key, cited_key = filed_parts[:precision], cited_parts[:precision]
        agrees = (
            cited_key >= filed_key if candidate.date_kind == "case_initiation" else cited_key == filed_key
        )
    return MatchResult.MATCH if agrees else MatchResult.MISMATCH
