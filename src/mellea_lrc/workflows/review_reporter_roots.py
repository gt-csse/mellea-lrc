"""Source-grounded follow-up on reporter roots that rules leave unresolved."""

from __future__ import annotations

import re
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Protocol

from mellea_lrc.courtlistener import CourtListenerDocket, CourtListenerOpinionCluster
from mellea_lrc.matching.literal_to_regex import fuzzy_literal
from mellea_lrc.model.citation_windows import after, before
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.fields.case_name import CaseName
from mellea_lrc.model.citations.full_reporter import FullReporterCitation
from mellea_lrc.model.citations.judgments import IdentityVerdict, MatchResult
from mellea_lrc.model.citations.reporter_lookup import (
    ReporterExactAmbiguityOutcome,
    ReporterExactLookupOutcome,
)
from mellea_lrc.model.citations.reporter_review import (
    AMBIGUOUS_REVIEW,
    UNIQUE_REVIEW,
    ReporterFieldAction,
    ReporterModelReview,
    ReporterReviewDecision,
    ReporterReviewResult,
)
from mellea_lrc.model.document import Document
from mellea_lrc.model.span import Span
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.judge_reporter_roots_rule import (
    AMBIGUOUS_RULE,
    UNIQUE_RULE,
    reporter_locator_compatible,
)

_FIELDS = ("case_name", "court", "date")
_REPORTER_RUNS = (UNIQUE_RULE, AMBIGUOUS_RULE, UNIQUE_REVIEW, AMBIGUOUS_REVIEW)
_REVIEW_SUBSTAGES = (
    (UNIQUE_REVIEW, ReporterExactLookupOutcome.UNIQUE),
    (AMBIGUOUS_REVIEW, ReporterExactLookupOutcome.AMBIGUOUS),
)


@dataclass(frozen=True, slots=True)
class ReporterReviewCandidate:
    """One saved opinion, its own docket, and prior rule comparisons."""

    cluster: CourtListenerOpinionCluster
    docket: CourtListenerDocket | None
    case_name_result: MatchResult | None
    court_result: MatchResult | None
    date_result: MatchResult | None
    passed_rules: bool

    def has_field(self, field: str) -> bool:
        """Whether the record provides material for comparison of this field."""
        if field == "case_name":
            return bool((self.cluster.case_name_full or "").strip() or (self.cluster.case_name or "").strip())
        if field == "court":
            return bool(self.cluster.court or self.cluster.court_id or (self.docket and self.docket.court_id))
        return bool((self.cluster.date_filed or "").strip())


@dataclass(frozen=True, slots=True)
class ReporterReviewContext:
    """The citation's bounded filing text and saved candidates in lookup order."""

    root: FullReporterCitation
    name_window: tuple[str, int]
    following_window: tuple[str, int]
    candidates: tuple[ReporterReviewCandidate, ...]

    @classmethod
    def from_document(cls, document: Document, root: FullReporterCitation) -> ReporterReviewContext:
        lookup = root.reporter_exact_lookup
        if lookup is None or lookup.response is None or not lookup.response.clusters:
            raise ValueError("Reporter review requires saved lookup candidates")
        resolution = root.reporter_exact_ambiguity_resolution
        passing = resolution.passing_candidate_indices if resolution is not None else ()
        candidate_dockets = {
            item.candidate_index: item.response for item in root.reporter_exact_candidate_dockets
        }
        if root.reporter_exact_docket is not None:
            candidate_dockets[0] = root.reporter_exact_docket.response
        judgments = [
            {item.candidate_index: item.result for item in getattr(root, f"{field}_judgments")}
            for field in _FIELDS
        ]
        return cls(
            root=root,
            name_window=before(document, root, 300),
            following_window=after(document, root, 180),
            candidates=tuple(
                ReporterReviewCandidate(
                    cluster=cluster,
                    docket=candidate_dockets.get(index),
                    case_name_result=judgments[0].get(index),
                    court_result=judgments[1].get(index),
                    date_result=judgments[2].get(index),
                    passed_rules=index in passing,
                )
                for index, cluster in enumerate(lookup.response.clusters)
            ),
        )

    def validate_decision(self, decision: ReporterReviewDecision) -> dict[str, Span]:
        """Check response evidence and return exact source spans for replacements."""
        choice = decision.selected_candidate_index
        if len(self.candidates) == 1 and choice != 0:
            raise ValueError("Select candidate 0 for a unique exact lookup")
        if choice is not None and not 0 <= choice < len(self.candidates):
            raise ValueError("Select a saved candidate index or return null")
        candidate = self.candidates[choice] if choice is not None else None
        corrections: dict[str, Span] = {}
        for field in _FIELDS:
            assessment = getattr(decision, field)
            reading = current_reading(getattr(self.root, field))
            has_filing = assessment.action is ReporterFieldAction.KEEP and reading is not None
            grounded_quote = reading.quote if has_filing else None
            if assessment.action is ReporterFieldAction.REPLACE:
                window, offset = self.name_window if field == "case_name" else self.following_window
                matches = _quote_matches(assessment.quote or "", window)
                if not matches:
                    raise ValueError(f"Copy the {field} replacement from its allowed filing window")
                match = matches[-1] if field == "case_name" else matches[0]
                corrections[field] = Span(offset + match.start(), offset + match.end())
                grounded_quote = match.group()
                has_filing = True
            if field == "case_name":
                _validate_name_normalization(grounded_quote, decision.case_name.normalized)
            has_evidence = has_filing and candidate is not None and candidate.has_field(field)
            if has_evidence and assessment.result is MatchResult.UNAVAILABLE:
                raise ValueError(
                    f"{field} and the selected record both have evidence; judge match or mismatch"
                )
            if not has_evidence and assessment.result is not MatchResult.UNAVAILABLE:
                raise ValueError(f"Use unavailable for {field} when either side lacks evidence")
        return corrections


class ReporterReviewer(Protocol):
    def __call__(
        self, context: ReporterReviewContext
    ) -> Awaitable[ReporterReviewDecision | ReporterReviewResult]: ...


async def review_reporter_roots(
    document: Document,
    *,
    reviewer: ReporterReviewer | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Review only unresolved unique and bounded ambiguous exact lookups."""
    runs = tuple(name for name in document.substage_runs if name in _REPORTER_RUNS)
    if AMBIGUOUS_RULE not in runs or runs != _REPORTER_RUNS[: len(runs)] or document._pending_substages():
        raise ValueError("Complete reporter rules and resume model review from an ordered checkpoint")
    for substage, outcome in _REVIEW_SUBSTAGES:
        if substage in runs:
            continue
        for root in document.roots:
            if not isinstance(root, FullReporterCitation) or root.identity_judgments:
                continue
            lookup = root.reporter_exact_lookup
            if lookup is None or lookup.outcome is not outcome:
                continue
            if outcome is ReporterExactLookupOutcome.AMBIGUOUS:
                resolution = root.reporter_exact_ambiguity_resolution
                if resolution is None:
                    raise ValueError("A saved ambiguous lookup requires prior rule assessment")
                if resolution.outcome is not ReporterExactAmbiguityOutcome.NO_UNIQUE_RULE_MATCH:
                    continue
            context = ReporterReviewContext.from_document(document, root)
            if reviewer is None:
                from mellea_lrc.workflows.reporter_mellea import MelleaReporterReviewer

                reviewer = MelleaReporterReviewer()
            response = await reviewer(context)
            result = (
                response
                if isinstance(response, ReporterReviewResult)
                else ReporterReviewResult(decision=response)
            )
            document = document.replace_citation(_apply_review(document.text, context, substage, result))
        document = document.complete_substage(substage)
        if checkpoint is not None:
            checkpoint(document)
    return document


def _quote_matches(quote: str, window: str) -> list[re.Match[str]]:
    clean = quote.strip()
    if not clean:
        return []
    start = r"(?<!\w)" if clean[0].isalnum() else ""
    end = r"(?!\w)" if clean[-1].isalnum() else ""
    literal = list(re.finditer(start + re.escape(clean) + end, window))
    if literal:
        return literal
    return list(re.finditer(start + fuzzy_literal(clean, whitespace=True, newline=True) + end, window))


def _validate_name_normalization(quote: str | None, normalized: CaseName | None) -> None:
    if quote is None:
        if normalized is not None:
            raise ValueError("Case-name normalization requires a grounded filing reading")
        return
    if normalized is None:
        raise ValueError("The case name has a filing reading; supply its structured normalization")
    try:
        written = CaseName.from_quote(quote)
    except ValueError as exc:
        raise ValueError("The proposed case-name quote does not support its structured form") from exc
    if normalized.kind is not written.kind or any(
        not _quote_matches(part, getattr(written, field) or "")
        for field in ("plaintiff", "defendant", "subject", "partial")
        if (part := getattr(normalized, field)) is not None
    ):
        raise ValueError("Normalize only case-name parts supported by the filing quote")


def _apply_review(
    source: str, context: ReporterReviewContext, substage: str, result: ReporterReviewResult
) -> FullReporterCitation:
    citation = context.root.record(substage)
    decision = result.decision
    if decision is not None:
        try:
            corrections = context.validate_decision(decision)
        except ValueError as exc:
            result = ReporterReviewResult(failure_reason=str(exc), attempts=result.attempts)
        else:
            citation = _apply_readings(source, citation, corrections, decision)
            if (choice := decision.selected_candidate_index) is not None:
                citation = _append_judgments(citation, choice, decision)
    return citation.with_reporter_model_review(
        ReporterModelReview(node_id=citation.nodes[-1].id, **result.model_dump(mode="python"))
    )


def _apply_readings(
    source: str,
    citation: FullReporterCitation,
    corrections: dict[str, Span],
    decision: ReporterReviewDecision,
) -> FullReporterCitation:
    for field in _FIELDS:
        if getattr(decision, field).action is ReporterFieldAction.NOT_STATED:
            citation = getattr(citation, f"with_{field}_not_stated")()
    prior_name = current_reading(citation.case_name)
    name_span = corrections.get("case_name") or (prior_name.span if prior_name is not None else None)
    normalized = decision.case_name.normalized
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


def _append_judgments(
    citation: FullReporterCitation, index: int, decision: ReporterReviewDecision
) -> FullReporterCitation:
    citation = citation.with_case_name_judgment(
        len(citation.case_name) - 1 if citation.case_name else None, index, decision.case_name.result
    )
    citation = citation.with_court_judgment(
        len(citation.court) - 1 if citation.court else None, index, decision.court.result
    )
    citation = citation.with_date_judgment(
        len(citation.date) - 1 if citation.date else None, index, decision.date.result
    )
    if any(
        assessment.result is MatchResult.MISMATCH
        for assessment in (decision.case_name, decision.court, decision.date)
    ):
        return citation.with_identity_judgment(IdentityVerdict.WRONG_IDENTITY)
    lookup = citation.reporter_exact_lookup
    if (
        decision.case_name.result is MatchResult.MATCH
        and lookup is not None
        and lookup.query is not None
        and lookup.response is not None
        and reporter_locator_compatible(lookup.response.clusters[index], lookup.query)
    ):
        return citation.with_identity_judgment(IdentityVerdict.CORRECT_IDENTITY)
    return citation
