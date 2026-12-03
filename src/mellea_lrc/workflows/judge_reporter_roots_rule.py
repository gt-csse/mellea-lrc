"""Judge the identity of reporter roots from saved exact lookup evidence."""

from __future__ import annotations

from datetime import date

from mellea_lrc.courtlistener import CourtListenerDocket, CourtListenerOpinionCluster
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.fields.case_name import CaseNameKind
from mellea_lrc.model.citations.fields.date import DateField
from mellea_lrc.model.citations.fields.reporter import normalize_reporter_locator
from mellea_lrc.model.citations.full_reporter import FullReporterCitation
from mellea_lrc.model.citations.judgments import IdentityVerdict, MatchResult
from mellea_lrc.model.citations.reporter_lookup import (
    REPORTER_LOOKUP_CANDIDATE_LIMIT,
    ReporterExactAmbiguityOutcome,
    ReporterExactAmbiguityResolution,
    ReporterExactLookupOutcome,
    ReporterExactLookupQuery,
)
from mellea_lrc.model.document import Document
from mellea_lrc.parsing.party_names import compare_case_names
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.retrieve_reporter_root_evidence import (
    CLUSTER_RETRIEVAL,
    DOCKET_RETRIEVAL,
    candidate_court_id,
)

UNIQUE_RULE = "validate_roots_citation_identity.lookup_reporter_roots.judge_unique_rule"
AMBIGUOUS_RULE = "validate_roots_citation_identity.lookup_reporter_roots.judge_ambiguous_rule"
_REPORTER_RUNS = (CLUSTER_RETRIEVAL, DOCKET_RETRIEVAL, UNIQUE_RULE, AMBIGUOUS_RULE)
_RULE_SUBSTAGES = (
    (UNIQUE_RULE, ReporterExactLookupOutcome.UNIQUE),
    (AMBIGUOUS_RULE, ReporterExactLookupOutcome.AMBIGUOUS),
)


def judge_reporter_roots_rule(document: Document, *, checkpoint: Checkpoint | None = None) -> Document:
    """Compare saved candidates at two resumable, provider-free boundaries."""
    runs = tuple(name for name in document.substage_runs if name in _REPORTER_RUNS)
    if DOCKET_RETRIEVAL not in runs:
        raise ValueError("Retrieve reporter clusters and linked dockets before rule judgment")
    if runs != _REPORTER_RUNS[: len(runs)] or document._pending_substages():
        raise ValueError("Resume reporter rule judgment from an ordered, completed checkpoint")
    for substage, outcome in _RULE_SUBSTAGES:
        if substage in runs:
            continue
        for root in document.roots:
            if not isinstance(root, FullReporterCitation):
                continue
            lookup = root.reporter_exact_lookup
            if lookup is None:
                raise ValueError("Reporter root is missing its saved exact lookup")
            if outcome is lookup.outcome:
                document = document.replace_citation(_judge_root(root, substage))
        document = document.complete_substage(substage)
        if checkpoint is not None:
            checkpoint(document)
    return document


def _judge_root(root: FullReporterCitation, substage: str) -> FullReporterCitation:
    lookup = root.reporter_exact_lookup
    if lookup is None or lookup.response is None or lookup.query is None:
        raise ValueError("Rule judgment requires a saved reporter query and candidates")
    citation = root.record(substage)
    candidates = lookup.response.clusters
    if len(candidates) >= REPORTER_LOOKUP_CANDIDATE_LIMIT:
        return citation.with_reporter_exact_ambiguity_resolution(
            ReporterExactAmbiguityResolution(
                node_id=citation.nodes[-1].id,
                outcome=ReporterExactAmbiguityOutcome.CANDIDATE_LIMIT_EXCEEDED,
            )
        )

    dockets = {item.candidate_index: item.response for item in citation.reporter_exact_candidate_dockets}
    if citation.reporter_exact_docket is not None:
        dockets[0] = citation.reporter_exact_docket.response
    passing: list[int] = []
    for index, candidate in enumerate(candidates):
        citation, passes = _compare_candidate(citation, lookup.query, index, candidate, dockets.get(index))
        if passes:
            passing.append(index)

    selected = passing[0] if len(passing) == 1 else None
    if lookup.outcome is ReporterExactLookupOutcome.AMBIGUOUS:
        citation = citation.with_reporter_exact_ambiguity_resolution(
            ReporterExactAmbiguityResolution(
                node_id=citation.nodes[-1].id,
                outcome=(
                    ReporterExactAmbiguityOutcome.UNIQUE_RULE_MATCH
                    if selected is not None
                    else ReporterExactAmbiguityOutcome.NO_UNIQUE_RULE_MATCH
                ),
                passing_candidate_indices=tuple(passing),
                selected_candidate_index=selected,
            )
        )
    if selected is not None:
        citation = citation.with_identity_judgment(IdentityVerdict.CORRECT_IDENTITY)
    return citation


def _compare_candidate(
    citation: FullReporterCitation,
    query: ReporterExactLookupQuery,
    index: int,
    candidate: CourtListenerOpinionCluster,
    docket: CourtListenerDocket | None,
) -> tuple[FullReporterCitation, bool]:
    """Save the actual field comparisons and assess the candidate."""
    name = current_reading(citation.case_name)
    name_result = MatchResult.UNAVAILABLE
    if name is not None:
        caption = (candidate.case_name_full or "").strip() or candidate.case_name
        if name.normalizable and caption:
            normalized = name.get_normalized()
            if normalized.kind is not CaseNameKind.PARTIAL:
                name_result = _match(compare_case_names(normalized, caption).qualifies)
        citation = citation.with_case_name_judgment(len(citation.case_name) - 1, index, name_result)
    results = [name_result]
    if (court := current_reading(citation.court)) is not None:
        court_id = candidate_court_id(
            candidate.court_id, candidate.court, docket.court_id if docket else None
        )
        court_result = (
            _match(court.get_normalized().id == court_id)
            if court.normalizable and court_id is not None
            else MatchResult.UNAVAILABLE
        )
        citation = citation.with_court_judgment(len(citation.court) - 1, index, court_result)
        results.append(court_result)
    if (reading := current_reading(citation.date)) is not None and candidate.date_filed:
        date_result = _date_result(reading, candidate.date_filed)
        citation = citation.with_date_judgment(len(citation.date) - 1, index, date_result)
        results.append(date_result)
    return citation, all(result is MatchResult.MATCH for result in results) and reporter_locator_compatible(
        candidate, query
    )


def _match(agrees: bool) -> MatchResult:
    return MatchResult.MATCH if agrees else MatchResult.MISMATCH


def _date_result(reading: DateField, written: str) -> MatchResult:
    if not reading.normalizable:
        return MatchResult.UNAVAILABLE
    source = reading.get_normalized()
    try:
        filed = date.fromisoformat(written[:10])
    except ValueError:
        if len(written) == 4 and written.isdecimal() and source.month is None:
            return _match(source.year == int(written))
        return MatchResult.UNAVAILABLE
    if source.month is None:
        return _match(source.year == filed.year)
    if source.day is None:
        return _match((source.year, source.month) == (filed.year, filed.month))
    return _match((source.year, source.month, source.day) == (filed.year, filed.month, filed.day))


def reporter_locator_compatible(
    candidate: CourtListenerOpinionCluster, query: ReporterExactLookupQuery
) -> bool:
    """An unreadable list is neutral, while a readable contradiction blocks admission."""
    parsed_any = False
    required = query.volume, query.edition, query.page
    for citation in candidate.citations:
        try:
            locator = normalize_reporter_locator(f"{citation.volume} {citation.reporter} {citation.page}")
        except ValueError:
            continue
        parsed_any = True
        if (locator.volume, locator.edition, locator.page) == required:
            return True
    return not parsed_any
