"""Search CourtListener and ground locators in fetched opinion and RECAP text."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from html.parser import HTMLParser
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

from mellea_lrc.core.json import serialize_value
from mellea_lrc.courtlistener import CourtListenerSearchResult
from mellea_lrc.model.citations.body_evidence import (
    BodyEvidence,
    BodyEvidenceFailure,
    BodySearch,
    BodySearchAttempt,
    BodySource,
)
from mellea_lrc.workflows.body_search.common import (
    body_excerpts,
    dated_evidence,
    quota_exhausted,
    quoted_phrase,
    request_with_retries,
)

MAX_PAGES = 2
MAX_HITS = 40
MAX_FETCHES = 8
_MAX_BODY_CHARS = 2_000_000
_OPINION_FIELDS = (
    "plain_text",
    "html_with_citations",
    "html_lawbox",
    "html_columbia",
    "html_anon_2020",
    "html",
    "xml_harvard",
)


class CourtListenerBodyClient(Protocol):
    """The saved search and detail methods used by the body providers."""

    def search(
        self, query: str, search_type: Literal["o", "rd"], cursor: str | None = None
    ) -> CourtListenerSearchResult: ...

    def get_opinion_body_record(self, opinion_id: str) -> dict[str, Any] | None: ...

    def get_recap_document(self, recap_document_id: str) -> dict[str, Any] | None: ...


class _TextOnlyHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.suppressed = 0

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.suppressed += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.suppressed:
            self.suppressed -= 1

    def handle_data(self, data: str) -> None:
        if not self.suppressed:
            self.parts.append(data)


def _body_text(record: dict[str, Any], *, opinion: bool) -> tuple[str, str | None]:
    fields = _OPINION_FIELDS if opinion else ("plain_text",)
    for name in fields:
        value = record.get(name)
        if not isinstance(value, str) or not value.strip():
            continue
        if len(value) > _MAX_BODY_CHARS:
            raise ValueError("Fetched body exceeds the character limit")
        if name == "plain_text":
            return value, name
        parser = _TextOnlyHTML()
        parser.feed(value)
        parser.close()
        text = " ".join(" ".join(parser.parts).split())
        if text:
            return text, name
    return "", None


def _id(value: object) -> str | None:
    if type(value) is int:
        return str(value) if value >= 0 else None
    return value if isinstance(value, str) and re.fullmatch(r"[0-9]+", value) else None


def _first_id(row: Mapping[str, object], *keys: str) -> str | None:
    return next((normalized for key in keys if (normalized := _id(row.get(key))) is not None), None)


def _body_ids(hit: Mapping[str, object], *, opinion: bool) -> tuple[str, ...]:
    if not opinion:
        identifier = _first_id(hit, "recap_document_id", "recapDocumentId", "id")
        return (identifier,) if identifier else ()
    found: list[str] = []
    for key in ("opinions", "sibling_ids", "siblingIds"):
        values = hit.get(key)
        if not isinstance(values, tuple | list):
            continue
        for item in values:
            identifier = (
                _first_id(item, "id", "opinion_id", "opinionId") if isinstance(item, Mapping) else _id(item)
            )
            if identifier is not None and identifier not in found:
                found.append(identifier)
    return tuple(found)


def _linked_cluster(record: dict[str, Any]) -> str | None:
    if value := _first_id(record, "cluster_id", "clusterId"):
        return value
    cluster = record.get("cluster")
    if isinstance(cluster, Mapping):
        return _first_id(cluster, "id")
    if isinstance(cluster, str):
        if value := _id(cluster):
            return value
        try:
            match = re.search(r"/clusters/([0-9]+)/?$", urlsplit(cluster).path)
        except ValueError:
            return None
        return match.group(1) if match else None
    return _id(cluster)


def _result_date_fields(
    record: dict[str, Any], hit: Mapping[str, object], *, opinion: bool, single_opinion: bool
) -> tuple[tuple[str, object], ...]:
    if opinion:
        fields = (("opinion.date_filed", record.get("date_filed")),)
        # A cluster date does not establish an issue date for its separate writings.
        if single_opinion:
            fields += (
                ("search.dateFiled", hit.get("dateFiled")),
                ("search.date_filed", hit.get("date_filed")),
            )
        return fields
    # The search hit's case filing date does not date the fetched RECAP document.
    return (
        ("recap_document.date_filed", record.get("date_filed")),
        ("recap_document.entry_date_filed", record.get("entry_date_filed")),
        ("search.entry_date_filed", hit.get("entry_date_filed")),
        ("search.entryDateFiled", hit.get("entryDateFiled")),
    )


def _body_record_evidence(
    record: dict[str, Any],
    hit: Mapping[str, object],
    item_id: str,
    *,
    opinion: bool,
    locator: str,
    source_text: str,
    cutoff: date | None,
) -> tuple[tuple[BodyEvidence, ...], BodyEvidenceFailure | None]:
    if _id(record.get("id")) != item_id:
        return (), _problem(
            "record_id_mismatch", "Detail endpoint returned a different record ID", item_id=item_id
        )
    parent = _first_id(hit, "cluster_id", "clusterId") if opinion else _first_id(hit, "docket_id", "docketId")
    linked = _linked_cluster(record) if opinion else _first_id(record, "docket_id", "docketId")
    if parent is not None and linked is not None and parent != linked:
        return (), _problem(
            "parent_id_mismatch", "Fetched item points to a different parent record", item_id=item_id
        )
    fields = _result_date_fields(
        record, hit, opinion=opinion, single_opinion=len(_body_ids(hit, opinion=opinion)) == 1
    )
    issued, basis, failure = dated_evidence(fields, cutoff, item_id)
    if failure is not None:
        return (), failure
    try:
        text, text_field = _body_text(record, opinion=opinion)
    except ValueError as error:
        return (), _problem("body_size_limit", str(error), item_id=item_id)
    if not text:
        return (), _problem("missing_full_text", "Fetched item has no usable text", item_id=item_id)
    url = record.get("absolute_url") or hit.get("absolute_url") or hit.get("absoluteUrl")
    excerpts = body_excerpts(
        body_id=item_id,
        parent_id=parent or linked,
        url=url if isinstance(url, str) else None,
        body=text,
        source=source_text,
        locator=locator,
        issued_on=issued,
        date_basis=basis,
        metadata={"text_field": text_field, "record_id": item_id},
    )
    return excerpts, None if excerpts else _problem(
        "no_independent_anchor",
        "Fetched text has no independent occurrence of the cited locator",
        item_id=item_id,
    )


def _problem(kind: str, message: str, *, item_id: str | None = None) -> BodyEvidenceFailure:
    return BodyEvidenceFailure(failure_type=kind, message=message, item_id=item_id)


def search_courtlistener_body(
    client: CourtListenerBodyClient,
    *,
    node_id: str,
    source: BodySource,
    locator: str,
    source_text: str,
    cutoff: date | None,
) -> BodySearch:
    """Fetch bounded text details for one exact locator query and save its trace."""
    opinion = source is BodySource.COURTLISTENER_OPINION
    search_type: Literal["o", "rd"] = "o" if opinion else "rd"
    query = quoted_phrase(locator)
    cursor = None
    cursors: set[str] = set()
    seen_ids: set[str] = set()
    hit_count = 0
    pages = []
    evidence: list[BodyEvidence] = []
    retries: list[BodyEvidenceFailure] = []
    failures: list[BodyEvidenceFailure] = []
    terminal = None
    for page_index in range(MAX_PAGES):
        page, terminal, failed_attempts = request_with_retries(
            lambda: client.search(query, search_type, cursor)
        )
        retries.extend(failed_attempts)
        if page is None:
            break
        pages.append(
            serialize_value(page.raw_page)
            if page.raw_page is not None
            else {
                "count": page.count,
                "results": serialize_value(page.results),
                "next_cursor": page.next_cursor,
            }
        )
        for hit in page.results:
            if hit_count >= MAX_HITS:
                terminal = _problem("hit_limit_reached", "CourtListener body search reached its hit limit")
                break
            hit_count += 1
            identifiers = _body_ids(hit, opinion=opinion)
            if not identifiers:
                failures.append(_problem("missing_body_id", "Search hit has no retrievable document ID"))
            for item_id in identifiers:
                if item_id in seen_ids:
                    continue
                if len(seen_ids) >= MAX_FETCHES:
                    terminal = _problem(
                        "candidate_limit_reached", "CourtListener body detail fetch limit reached"
                    )
                    break
                seen_ids.add(item_id)
                fetch = client.get_opinion_body_record if opinion else client.get_recap_document
                record, failure, failed_attempts = request_with_retries(
                    lambda: fetch(item_id), item_id=item_id
                )
                retries.extend(failed_attempts)
                if failure is None and record is not None:
                    excerpts, failure = _body_record_evidence(
                        record,
                        hit,
                        item_id,
                        opinion=opinion,
                        locator=locator,
                        source_text=source_text,
                        cutoff=cutoff,
                    )
                    evidence.extend(excerpts)
                elif failure is None:
                    failure = _problem("missing_record", "No detail record was returned", item_id=item_id)
                if failure is not None:
                    failures.append(failure)
                    if quota_exhausted(failure):
                        terminal = failure
                        break
            if terminal is not None:
                break
        if terminal is not None:
            break
        cursor = page.next_cursor
        if cursor is None:
            if page.raw_page is not None and page.raw_page.get("next"):
                terminal = _problem("incomplete_pagination", "CourtListener returned no usable next cursor")
            break
        if cursor in cursors:
            terminal = _problem("invalid_pagination", "CourtListener returned a repeated cursor")
            break
        if page_index + 1 == MAX_PAGES:
            terminal = _problem("page_limit_reached", "CourtListener body search reached its page limit")
        cursors.add(cursor)
    return BodySearch(
        node_id=node_id,
        source=source,
        retrospective_date=cutoff,
        attempts=(
            BodySearchAttempt(
                query=query, pages=tuple(pages), failure=terminal, retry_failures=tuple(retries)
            ),
        ),
        evidence=tuple(evidence),
        failures=tuple(failures),
    )
