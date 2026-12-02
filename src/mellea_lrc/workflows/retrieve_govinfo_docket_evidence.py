"""Record GovInfo USCOURTS search evidence for selected docket roots."""

from __future__ import annotations

import re
import time
from collections.abc import Collection
from contextlib import ExitStack
from typing import Protocol

from pydantic import JsonValue

from mellea_lrc.core.json import serialize_value
from mellea_lrc.govinfo import GovInfoClient, GovInfoError, GovInfoSearchPage
from mellea_lrc.matching.docket_numbers import MINIMUM_SIMILARITY_PERCENT, docket_number_similarity
from mellea_lrc.model.citations import FullDocketCitation
from mellea_lrc.model.citations.govinfo_lookup import (
    GovInfoDocketLookup,
    GovInfoLookupAttempt,
    GovInfoLookupCandidate,
    GovInfoLookupFailure,
    govinfo_candidate_fields,
)
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.retrieve_docket_root_evidence import SUBSTAGE as COURTLISTENER_EVIDENCE

SUBSTAGE = "validate_roots_citation_identity.lookup_docket_roots.retrieve_govinfo_dockets"
MAX_PAGES_PER_ATTEMPT = 10
MAX_RETRIES_PER_PAGE = 2
MAX_RETRY_DELAY_SECONDS = 60.0


class GovInfoSearchClient(Protocol):
    """The package search contract used by the fallback."""

    def search(self, query: str, *, offset_mark: str = "*", page_size: int = 100) -> GovInfoSearchPage: ...


def _docket_query(number: str) -> str:
    escaped = number.replace("\\", "\\\\").replace('"', '\\"')
    return f'collection:uscourts casenumber:("{escaped}")'


def _query_numbers(number: str) -> tuple[str, ...]:
    """Include a hyphenated search spelling for a compact CM/ECF number."""
    if re.fullmatch(r"[0-9]{7}", number):
        return number, f"{number[:2]}-{number[2:]}"
    return (number,)


def _failure(error: GovInfoError) -> GovInfoLookupFailure:
    return GovInfoLookupFailure(
        failure_type=error.failure_type,
        message=str(error),
        upstream_status_code=error.upstream_status_code,
        url=error.url,
        upstream_detail=serialize_value(error.upstream_detail),
        retry_after_seconds=error.retry_after_seconds,
    )


def _retry_delay(error: GovInfoError, retry_index: int) -> float | None:
    status = error.upstream_status_code
    if not (
        error.failure_type == "transport_error" or status == 429 or (status is not None and status >= 500)
    ):
        return None
    delay = error.retry_after_seconds
    if delay is None:
        return 2.0**retry_index
    return delay if delay <= MAX_RETRY_DELAY_SECONDS else None


def _search_page(
    client: GovInfoSearchClient, query: str, offset: str
) -> tuple[GovInfoSearchPage | None, tuple[GovInfoLookupFailure, ...], GovInfoLookupFailure | None]:
    retries = []
    for index in range(MAX_RETRIES_PER_PAGE + 1):
        try:
            return client.search(query, offset_mark=offset), tuple(retries), None
        except GovInfoError as error:
            failure = _failure(error)
            delay = _retry_delay(error, index)
            if delay is None or index == MAX_RETRIES_PER_PAGE:
                return None, tuple(retries), failure
            retries.append(failure)
            time.sleep(delay)
    raise AssertionError("Bounded GovInfo retries did not return")


def _shortlist(candidates: list[GovInfoLookupCandidate]) -> tuple[int, ...]:
    seen: set[str] = set()
    indices: list[int] = []
    for index, candidate in enumerate(candidates):
        if candidate.docket_similarity < MINIMUM_SIMILARITY_PERCENT:
            continue
        if candidate.package_id is not None:
            if candidate.package_id in seen:
                continue
            seen.add(candidate.package_id)
        indices.append(index)
    return tuple(indices)


def _search_attempt(
    client: GovInfoSearchClient, query: str, source_number: str, attempt_index: int
) -> tuple[GovInfoLookupAttempt, list[GovInfoLookupCandidate]]:
    pages: list[dict[str, JsonValue]] = []
    candidates: list[GovInfoLookupCandidate] = []
    retries: list[GovInfoLookupFailure] = []
    failure: GovInfoLookupFailure | None = None
    count: int | None = None
    next_marks: list[str] = []
    offset = "*"
    seen_offsets = {offset}
    for page_index in range(MAX_PAGES_PER_ATTEMPT):
        page, retry_failures, failure = _search_page(client, query, offset)
        retries.extend(retry_failures)
        if page is None:
            break
        pages.append(page.raw_json)
        count = page.count
        for result_index, result in enumerate(page.results):
            package, granule, court, number = govinfo_candidate_fields(result)
            candidates.append(
                GovInfoLookupCandidate(
                    attempt_index=attempt_index,
                    page_index=page_index,
                    result_index=result_index,
                    package_id=package,
                    granule_id=granule,
                    court_code=court,
                    docket_number=number,
                    docket_similarity=docket_number_similarity(source_number, number),
                )
            )
        next_mark = page.next_offset_mark
        next_marks.append(next_mark or "")
        if len(candidates) >= count:
            break
        if next_mark is None or next_mark in seen_offsets:
            failure = GovInfoLookupFailure(
                failure_type="invalid_pagination",
                message="GovInfo search still has results but returned a missing or repeated offset mark",
            )
            break
        if len(pages) == MAX_PAGES_PER_ATTEMPT:
            failure = GovInfoLookupFailure(
                failure_type="page_limit_reached",
                message=f"GovInfo search still has results after {MAX_PAGES_PER_ATTEMPT} pages",
            )
            break
        offset = next_mark
        seen_offsets.add(offset)

    return GovInfoLookupAttempt(
        query=query,
        pages=tuple(pages),
        count=count,
        next_offset_marks=tuple(next_marks),
        retry_failures=tuple(retries),
        failure=failure,
    ), candidates


def _lookup(
    client: GovInfoSearchClient, citation: FullDocketCitation, source_number: str
) -> tuple[GovInfoDocketLookup, GovInfoLookupFailure | None]:
    attempts: list[GovInfoLookupAttempt] = []
    candidates: list[GovInfoLookupCandidate] = []
    cooldown = None
    for number in _query_numbers(source_number):
        attempt, found = _search_attempt(client, _docket_query(number), source_number, len(attempts))
        attempts.append(attempt)
        candidates.extend(found)
        failure = attempt.failure
        if failure is not None and (
            failure.upstream_status_code == 429 or failure.retry_after_seconds is not None
        ):
            cooldown = GovInfoLookupFailure(
                failure_type="deferred_by_cooldown",
                message="An earlier GovInfo search reached a provider cooldown",
                upstream_status_code=failure.upstream_status_code,
                retry_after_seconds=failure.retry_after_seconds,
            )
            break
    return GovInfoDocketLookup(
        node_id=citation.nodes[-1].id,
        attempts=tuple(attempts),
        candidates=tuple(candidates),
        shortlisted_candidate_indices=_shortlist(candidates),
    ), cooldown


def retrieve_govinfo_docket_evidence(
    document: Document,
    *,
    root_ids: Collection[str],
    client: GovInfoSearchClient | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Save fallback evidence for docket roots selected after CourtListener search."""
    if COURTLISTENER_EVIDENCE not in document.substage_runs or document._pending_substages():
        raise ValueError("Start GovInfo lookup from a completed CourtListener docket evidence checkpoint")
    selected = set(root_ids)
    docket_roots = {root.id: root for root in document.roots if isinstance(root, FullDocketCitation)}
    if isinstance(root_ids, str) or len(selected) != len(root_ids) or not selected <= docket_roots.keys():
        raise ValueError("GovInfo fallback requires distinct docket root IDs")
    if any(docket_roots[root_id].docket_lookup is None for root_id in selected):
        raise ValueError("Each selected root needs saved CourtListener docket evidence")
    if SUBSTAGE in document.substage_runs:
        completed = {root.id for root in docket_roots.values() if root.govinfo_docket_lookup is not None}
        if selected != completed:
            raise ValueError("Rewind before the GovInfo checkpoint to change fallback roots")
        return document

    cooldown: GovInfoLookupFailure | None = None
    with ExitStack() as stack:
        for root in docket_roots.values():
            if root.id not in selected:
                continue
            recorded = root.record(SUBSTAGE)
            span = root.locator[-1].number_span
            number = document.text[span.start : span.end]
            if cooldown is not None:
                lookup = GovInfoDocketLookup(node_id=recorded.nodes[-1].id, failure=cooldown)
            elif number.strip():
                if client is None:
                    service = GovInfoClient()
                    stack.callback(service.close)
                    client = service
                lookup, cooldown = _lookup(client, recorded, number)
            else:
                lookup = GovInfoDocketLookup(
                    node_id=recorded.nodes[-1].id,
                    failure=GovInfoLookupFailure(
                        failure_type="missing_docket_number",
                        message="The source docket-number span has no searchable text",
                    ),
                )
            document = document.replace_citation(recorded.with_govinfo_docket_lookup(lookup))
    document = document.complete_substage(SUBSTAGE)
    if checkpoint is not None:
        checkpoint(document)
    return document
