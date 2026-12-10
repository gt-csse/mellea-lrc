"""Retrieve checkpointed CourtListener evidence for native docket roots."""

from __future__ import annotations

import json
import re
import time
from contextlib import ExitStack
from itertools import product
from math import isfinite
from typing import Protocol

from mellea_lrc.core.json import JsonValue, serialize_value
from mellea_lrc.courtlistener import CourtListenerClient, CourtListenerError, CourtListenerSearchResult
from mellea_lrc.matching.docket_numbers import MINIMUM_SIMILARITY_PERCENT, docket_number_similarity
from mellea_lrc.model.citations import FullDocketCitation
from mellea_lrc.model.citations.docket_lookup import (
    DocketLookup,
    DocketLookupAttempt,
    DocketLookupCandidate,
    DocketLookupFailure,
    DocketSearchSource,
    record_docket_number,
    record_identifier,
)
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.grow_roots import Checkpoint

SUBSTAGE = "validate_roots_citation_identity.lookup_docket_roots.retrieve_courtlistener_dockets"
MAX_PAGES_PER_ATTEMPT = 10
MAX_RETRIES_PER_PAGE = 2
MAX_RETRY_DELAY_SECONDS = 60.0

_ROOT_GROUPING = "grow_roots.form_root_groups.form_roots"
_SEARCH_TYPES: tuple[DocketSearchSource, ...] = ("d", "o")
_QUERY_SPECIAL = re.compile(r"(\\|&&|\|\||[+!(){}\[\]^\"~*?:/\-])")
_DIGIT_RUN = re.compile(r"[0-9]+")


class DocketSearchClient(Protocol):
    """The existing docket and opinion search contract used by this step."""

    def search(
        self, query: str, search_type: DocketSearchSource, cursor: str | None = None
    ) -> CourtListenerSearchResult: ...


def _query(number: str) -> str:
    escaped = _QUERY_SPECIAL.sub(r"\\\1", number)
    return f"docketNumber:({escaped})"


def _queries(number: str) -> tuple[str, ...]:
    full = _query(number)
    runs = _DIGIT_RUN.findall(number)
    if len(runs) < 2:
        return (full,)
    broad = _query(" ".join(runs[-2:]))
    return (full,) if broad == full else (full, broad)


def _failure(error: CourtListenerError) -> DocketLookupFailure:
    return DocketLookupFailure(
        failure_type=error.failure_type,
        message=str(error) or type(error).__name__,
        upstream_status_code=error.upstream_status_code,
        retry_after_seconds=_retry_after(error),
        url=error.url,
        upstream_detail=json.loads(json.dumps(error.upstream_detail, default=str)),
    )


def _retry_after_seconds(detail: object) -> float | None:
    if isinstance(detail, str):
        try:
            detail = json.loads(detail)
        except ValueError:
            return None
    if isinstance(detail, dict):
        seconds = detail.get("retry_after_seconds")
        if (
            isinstance(seconds, int | float)
            and not isinstance(seconds, bool)
            and 0 <= seconds
            and isfinite(seconds)
        ):
            return float(seconds)
    return None


def _retry_after(error: CourtListenerError) -> float | None:
    delays = (error.retry_after_seconds, _retry_after_seconds(error.upstream_detail))
    return max((delay for delay in delays if delay is not None), default=None)


def _retry_delay(error: CourtListenerError, retry_index: int) -> float | None:
    """Retry transient transport errors or a throttle with a short cooldown."""
    backoff = min(2.0**retry_index, MAX_RETRY_DELAY_SECONDS)
    if error.upstream_status_code != 429:
        if error.failure_type in {"upstream_timeout", "upstream_request_error"}:
            return backoff
        return None
    delay = _retry_after(error)
    if delay is None:
        return backoff
    return delay if delay <= MAX_RETRY_DELAY_SECONDS else None


def _search_page(
    client: DocketSearchClient, query: str, search_type: DocketSearchSource, cursor: str | None
) -> tuple[CourtListenerSearchResult | None, tuple[DocketLookupFailure, ...], DocketLookupFailure | None]:
    retries: list[DocketLookupFailure] = []
    for index in range(MAX_RETRIES_PER_PAGE + 1):
        try:
            return client.search(query, search_type, cursor=cursor), tuple(retries), None
        except CourtListenerError as error:
            failure = _failure(error)
            delay = _retry_delay(error, index)
            if delay is None or index == MAX_RETRIES_PER_PAGE:
                return None, tuple(retries), failure
            retries.append(failure)
            time.sleep(delay)
    raise AssertionError("Bounded search retries did not return a result")


def _saved_page(page: CourtListenerSearchResult) -> dict[str, JsonValue]:
    """Make the immutable upstream JSON containers serializable."""
    if page.raw_page is not None:
        value = serialize_value(page.raw_page)
        assert isinstance(value, dict)
        return value
    return {
        "count": page.count,
        "results": serialize_value(page.results),
        "next_cursor": page.next_cursor,
        "previous_cursor": page.previous_cursor,
    }


def _shortlist(candidates: list[DocketLookupCandidate]) -> tuple[int, ...]:
    indices: list[int] = []
    seen: set[tuple[DocketSearchSource, str]] = set()
    for index, candidate in enumerate(candidates):
        if candidate.docket_similarity < MINIMUM_SIMILARITY_PERCENT:
            continue
        if candidate.record_id is not None:
            key = (candidate.source_type, candidate.record_id)
            if key in seen:
                continue
            seen.add(key)
        indices.append(index)
    return tuple(indices)


def _search_attempt(
    client: DocketSearchClient,
    query: str,
    search_type: DocketSearchSource,
    source_number: str,
    attempt_index: int,
) -> tuple[DocketLookupAttempt, list[DocketLookupCandidate]]:
    pages: list[dict[str, JsonValue]] = []
    candidates: list[DocketLookupCandidate] = []
    retries: list[DocketLookupFailure] = []
    failure: DocketLookupFailure | None = None
    cursor: str | None = None
    seen_cursors: set[str] = set()
    for page_index in range(MAX_PAGES_PER_ATTEMPT):
        page, retry_failures, failure = _search_page(client, query, search_type, cursor)
        retries.extend(retry_failures)
        if page is None:
            break
        saved = _saved_page(page)
        pages.append(saved)
        results = saved.get("results", [])
        assert isinstance(results, list)
        for result_index, result in enumerate(results):
            assert isinstance(result, dict)
            number = record_docket_number(result)
            candidates.append(
                DocketLookupCandidate(
                    source_type=search_type,
                    record_id=record_identifier(result, search_type),
                    attempt_index=attempt_index,
                    page_index=page_index,
                    result_index=result_index,
                    docket_number=number,
                    docket_similarity=docket_number_similarity(source_number, number),
                )
            )

        next_link = saved.get("next")
        cursor = page.next_cursor
        if cursor is None and next_link is None:
            break
        url = next_link if isinstance(next_link, str) else None
        if page_index + 1 == MAX_PAGES_PER_ATTEMPT:
            failure = DocketLookupFailure(
                failure_type="page_limit_reached",
                message=f"CourtListener search still has results after {MAX_PAGES_PER_ATTEMPT} pages",
                url=url,
            )
            break
        if cursor is None or cursor in seen_cursors:
            failure = DocketLookupFailure(
                failure_type="invalid_pagination",
                message="CourtListener search returned a missing or repeated cursor",
                url=url,
            )
            break
        seen_cursors.add(cursor)

    return DocketLookupAttempt(
        source_type=search_type,
        query=query,
        pages=tuple(pages),
        retry_failures=tuple(retries),
        failure=failure,
    ), candidates


def _lookup(
    client: DocketSearchClient, citation: FullDocketCitation, number: str
) -> tuple[DocketLookup, DocketLookupFailure | None]:
    attempts: list[DocketLookupAttempt] = []
    candidates: list[DocketLookupCandidate] = []
    cooldown = None
    for query, search_type in product(_queries(number), _SEARCH_TYPES):
        attempt, found = _search_attempt(client, query, search_type, number, len(attempts))
        attempts.append(attempt)
        candidates.extend(found)
        failure = attempt.failure
        if (
            failure is not None
            and failure.upstream_status_code == 429
            and failure.retry_after_seconds is not None
        ):
            cooldown = DocketLookupFailure(
                failure_type="deferred_by_cooldown",
                message="An earlier search reached a provider cooldown",
                upstream_status_code=failure.upstream_status_code,
                retry_after_seconds=failure.retry_after_seconds,
                upstream_detail=failure.upstream_detail,
            )
            break
    return DocketLookup(
        node_id=citation.nodes[-1].id,
        attempts=tuple(attempts),
        candidates=tuple(candidates),
        shortlisted_candidate_indices=_shortlist(candidates),
    ), cooldown


def retrieve_docket_root_evidence(
    document: Document, *, client: DocketSearchClient | None = None, checkpoint: Checkpoint | None = None
) -> Document:
    """Save docket and opinion search evidence without making identity judgments."""
    if _ROOT_GROUPING not in document.substage_runs or document._pending_substages():
        raise ValueError("Start docket lookup from a completed root-grouping checkpoint")
    if SUBSTAGE in document.substage_runs:
        return document
    cooldown: DocketLookupFailure | None = None
    with ExitStack() as stack:
        for root in document.roots:
            if not isinstance(root, FullDocketCitation):
                continue
            recorded = root.record(SUBSTAGE)
            reading = root.locator[-1]
            span = reading.number_span
            number = document.text[span.start : span.end]
            if cooldown is not None:
                lookup = DocketLookup(node_id=recorded.nodes[-1].id, failure=cooldown)
            elif number.strip():
                if client is None:
                    service = CourtListenerClient()
                    stack.callback(service.session.close)
                    client = service
                lookup, cooldown = _lookup(client, recorded, number)
            else:
                lookup = DocketLookup(
                    node_id=recorded.nodes[-1].id,
                    failure=DocketLookupFailure(
                        failure_type="missing_docket_number",
                        message="The source docket-number span has no searchable text",
                    ),
                )
            document = document.replace_citation(recorded.with_docket_lookup(lookup))
    document = document.complete_substage(SUBSTAGE)
    if checkpoint is not None:
        checkpoint(document)
    return document
