"""Search GovInfo and ground locator evidence in dated individual USCOURTS opinions."""

from __future__ import annotations

from datetime import date
from io import BytesIO
from typing import Any, Literal, Protocol

from pypdf import PdfReader

from mellea_lrc.govinfo.client import GovInfoGranulesPage, GovInfoSearchPage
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

MAX_SEARCH_PAGES = 2
MAX_FALLBACK_PACKAGES = 2
MAX_GRANULE_PAGES = 5
MAX_CANDIDATES = 24
MAX_PDF_DOWNLOADS = 8
MAX_EVIDENCE = 12
_MAX_PDF_PAGES = 300
_MAX_BODY_CHARS = 2_000_000


class GovInfoBodyClient(Protocol):
    """The granule-level evidence endpoints used by the locator workflow."""

    def search(
        self,
        query: str,
        *,
        offset_mark: str = "*",
        page_size: int = 100,
        result_level: Literal["package", "default"] = "package",
    ) -> GovInfoSearchPage: ...

    def list_granules(
        self, package_id: str, *, offset_mark: str = "*", page_size: int = 100
    ) -> GovInfoGranulesPage: ...

    def get_granule_summary(self, package_id: str, granule_id: str) -> dict[str, Any]: ...

    def download_granule_pdf(self, package_id: str, granule_id: str) -> bytes: ...


def _problem(kind: str, message: str, *, item_id: str | None = None) -> BodyEvidenceFailure:
    return BodyEvidenceFailure(failure_type=kind, message=message, item_id=item_id)


def _search_pages(
    client: GovInfoBodyClient,
    query: str,
) -> tuple[BodySearchAttempt, list[dict[str, Any]]]:
    pages = []
    rows: list[dict[str, Any]] = []
    retries: list[BodyEvidenceFailure] = []
    terminal = None
    mark = "*"
    seen = {mark}
    for _ in range(MAX_SEARCH_PAGES):
        page, terminal, failed_attempts = request_with_retries(
            lambda: client.search(query, offset_mark=mark, page_size=25, result_level="default")
        )
        retries.extend(failed_attempts)
        if page is None:
            break
        pages.append(page.raw_json)
        rows.extend(page.results)
        next_mark = page.next_offset_mark
        if len(rows) >= page.count:
            break
        if next_mark is None or next_mark in seen:
            terminal = _problem(
                "incomplete_pagination", "GovInfo search has remaining results and no new offset mark"
            )
            break
        seen.add(next_mark)
        mark = next_mark
    else:
        terminal = _problem("page_limit_reached", "GovInfo search reached its page limit")
    return BodySearchAttempt(
        query=query, pages=tuple(pages), failure=terminal, retry_failures=tuple(retries)
    ), rows


def _granule_entries(
    client: GovInfoBodyClient,
    package_id: str,
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], tuple[BodyEvidenceFailure, ...], BodyEvidenceFailure | None
]:
    pages = []
    granules: list[dict[str, Any]] = []
    retries: list[BodyEvidenceFailure] = []
    terminal = None
    mark = "*"
    seen = {mark}
    for _ in range(MAX_GRANULE_PAGES):
        try:
            page, terminal, failed_attempts = request_with_retries(
                lambda: client.list_granules(package_id, offset_mark=mark, page_size=40), item_id=package_id
            )
        except ValueError:
            terminal = _problem(
                "invalid_package_id", "GovInfo package identifier is invalid", item_id=package_id
            )
            break
        retries.extend(failed_attempts)
        if page is None:
            break
        pages.append(page.raw_json)
        granules.extend(page.granules)
        next_mark = page.next_offset_mark
        if len(granules) >= page.count:
            break
        if len(granules) >= MAX_CANDIDATES:
            terminal = _problem(
                "granule_limit_reached", "GovInfo reached the granule candidate limit", item_id=package_id
            )
            break
        if next_mark is None or next_mark in seen:
            terminal = _problem(
                "incomplete_pagination",
                "GovInfo has remaining granules and no new offset mark",
                item_id=package_id,
            )
            break
        seen.add(next_mark)
        mark = next_mark
    else:
        terminal = _problem(
            "page_limit_reached", "GovInfo granule listing reached its page limit", item_id=package_id
        )
    return pages, granules, tuple(retries), terminal


def _pdf_text(data: bytes) -> str:
    document = PdfReader(BytesIO(data), strict=False)
    if len(document.pages) > _MAX_PDF_PAGES:
        raise ValueError("GovInfo opinion exceeds the PDF page limit")
    parts: list[str] = []
    text_chars = 0
    for page in document.pages:
        part = page.extract_text() or ""
        text_chars += len(part)
        if text_chars > _MAX_BODY_CHARS:
            raise ValueError("GovInfo opinion exceeds the extracted character limit")
        parts.append(part)
    return "\n".join(parts)


def _granule_evidence(
    client: GovInfoBodyClient,
    *,
    package_id: str,
    granule_id: str,
    listed_issue_date: object,
    locator: str,
    source_text: str,
    cutoff: date | None,
) -> tuple[tuple[BodyEvidence, ...], tuple[BodyEvidenceFailure, ...], BodyEvidenceFailure | None, bool]:
    try:
        summary, failure, retries = request_with_retries(
            lambda: client.get_granule_summary(package_id, granule_id), item_id=granule_id
        )
    except ValueError:
        return (
            (),
            (),
            _problem("invalid_granule_id", "GovInfo granule identifier is invalid", item_id=granule_id),
            False,
        )
    if failure is not None:
        return (), retries, failure, False
    if summary is None or summary.get("packageId") != package_id or summary.get("granuleId") != granule_id:
        return (
            (),
            retries,
            _problem("record_id_mismatch", "GovInfo returned a different granule", item_id=granule_id),
            False,
        )
    issued, basis, failure = dated_evidence(
        (
            ("granule.granuleDate", summary.get("granuleDate")),
            ("granule.dateIssued", summary.get("dateIssued")),
            ("granule_list.dateIssued", listed_issue_date),
        ),
        cutoff,
        granule_id,
    )
    if failure is not None:
        return (), retries, failure, False
    pdf, failure, pdf_retries = request_with_retries(
        lambda: client.download_granule_pdf(package_id, granule_id), item_id=granule_id
    )
    retries += pdf_retries
    if failure is not None:
        return (), retries, failure, True
    if not pdf:
        return (), retries, _problem("missing_pdf", "GovInfo returned no PDF body", item_id=granule_id), True
    try:
        text = _pdf_text(pdf)
    except Exception:
        return (
            (),
            retries,
            _problem(
                "pdf_extraction_error",
                "GovInfo PDF did not yield bounded extractable text",
                item_id=granule_id,
            ),
            True,
        )
    excerpts = body_excerpts(
        body_id=granule_id,
        parent_id=package_id,
        url=f"https://www.govinfo.gov/app/details/{package_id}/{granule_id}",
        body=text,
        source=source_text,
        locator=locator,
        issued_on=issued,
        date_basis=basis,
        metadata={"text_field": "pdf", "granule_id": granule_id},
    )
    return (
        excerpts,
        retries,
        None
        if excerpts
        else _problem(
            "no_independent_anchor",
            "Fetched GovInfo text has no independent occurrence of the locator",
            item_id=granule_id,
        ),
        True,
    )


def search_govinfo_body(
    client: GovInfoBodyClient,
    *,
    node_id: str,
    locator: str,
    source_text: str,
    cutoff: date | None,
) -> BodySearch:
    """Fetch text only when the individual opinion's metadata satisfies the cutoff."""
    query = f"collection:uscourts and {quoted_phrase(locator)}"
    attempt, results = _search_pages(client, query)
    pages = []
    evidence: list[BodyEvidence] = []
    failures: list[BodyEvidenceFailure] = []
    retries = list(attempt.retry_failures)
    packages: set[str] = set()
    seen: set[tuple[str, str]] = set()
    downloads = 0
    stop = quota_exhausted(attempt.failure)
    for result in results:
        if stop:
            break
        package = result.get("packageId") or result.get("package_id")
        if not isinstance(package, str) or not package.startswith("USCOURTS-"):
            continue
        granule = result.get("granuleId") or result.get("granule_id")
        listed = not isinstance(granule, str) or not granule
        if not listed:
            candidates = (result,)
        else:
            if package in packages:
                continue
            if len(packages) >= MAX_FALLBACK_PACKAGES:
                failures.append(
                    _problem(
                        "package_limit_reached", "GovInfo reached its package listing limit", item_id=package
                    )
                )
                continue
            packages.add(package)
            discovered, candidates, failed_attempts, failure = _granule_entries(client, package)
            pages.extend(discovered)
            retries.extend(failed_attempts)
            if failure is not None:
                failures.append(failure)
                if quota_exhausted(failure):
                    break
        for candidate in candidates:
            identifier = candidate.get("granuleId") or candidate.get("granule_id")
            if not isinstance(identifier, str) or not identifier:
                failures.append(
                    _problem("missing_granule_id", "GovInfo result has no granule ID", item_id=package)
                )
                continue
            key = (package, identifier)
            if key in seen:
                continue
            if len(seen) >= MAX_CANDIDATES or downloads >= MAX_PDF_DOWNLOADS or len(evidence) >= MAX_EVIDENCE:
                failures.append(
                    _problem("candidate_limit_reached", "GovInfo reached its opinion fetch limit")
                )
                stop = True
                break
            seen.add(key)
            found, failed_attempts, failure, downloaded = _granule_evidence(
                client,
                package_id=package,
                granule_id=identifier,
                listed_issue_date=candidate.get("dateIssued") if listed else None,
                locator=locator,
                source_text=source_text,
                cutoff=cutoff,
            )
            downloads += int(downloaded)
            evidence.extend(found[: MAX_EVIDENCE - len(evidence)])
            retries.extend(failed_attempts)
            if failure is not None:
                failures.append(failure)
                if quota_exhausted(failure):
                    stop = True
                    break
    return BodySearch(
        node_id=node_id,
        source=BodySource.GOVINFO_OPINION,
        retrospective_date=cutoff,
        attempts=(attempt.model_copy(update={"retry_failures": tuple(retries)}),),
        discovery_pages=tuple(pages),
        evidence=tuple(evidence),
        failures=tuple(failures),
    )
