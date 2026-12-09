"""Distinguish terminal provider interruptions from a finished search."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from mellea_lrc.courtlistener.client import CourtListenerError
from mellea_lrc.govinfo.client import GovInfoError
from mellea_lrc.model.citations.body_evidence import BodyEvidenceFailure
from mellea_lrc.model.citations.full_docket import FullDocketCitation
from mellea_lrc.run_checkpoint import RunError

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mellea_lrc.model.citations.docket_lookup import DocketLookupFailure
    from mellea_lrc.model.document import Document

_TRANSPORT_FAILURES = {"transport_error", "upstream_timeout", "upstream_request_error"}


def _retryable(status: int | None, failure_type: str) -> bool:
    return (
        status in {408, 429}
        or (status is not None and 500 <= status < 600)
        or failure_type in _TRANSPORT_FAILURES
    )


def retry_after(error: object) -> float | None:
    seconds = getattr(error, "retry_after_seconds", None)
    detail = getattr(error, "upstream_detail", None)
    if seconds is None and isinstance(detail, dict):
        seconds = detail.get("retry_after_seconds")
    if (
        isinstance(seconds, (int, float))
        and not isinstance(seconds, bool)
        and isfinite(seconds)
        and seconds >= 0
    ):
        return float(seconds)
    return None


def provider_retry_after(error: BaseException) -> float | None:
    if isinstance(error, (CourtListenerError, GovInfoError)) and _retryable(
        error.upstream_status_code, error.failure_type
    ):
        return retry_after(error)
    if isinstance(error, ProviderInterruption):
        return error.retry_after_seconds
    return None


class ProviderInterruption(RunError):
    """A completed-looking retrieval checkpoint requires another attempt."""

    def __init__(self, substage: str, retry_after_seconds: float | None) -> None:
        super().__init__(f"Transient provider failure at {substage}")
        self.retry_after_seconds = retry_after_seconds


def _terminal_failures(
    document: Document, substage: str
) -> Iterator[BodyEvidenceFailure | DocketLookupFailure]:
    for root in document.roots:
        nodes = {node.id for node in root.nodes if node.substage == substage}
        if isinstance(root, FullDocketCitation):
            for lookup in (root.docket_lookup, root.govinfo_docket_lookup):
                if lookup is not None and lookup.node_id in nodes:
                    if lookup.failure is not None:
                        yield lookup.failure
                    yield from (attempt.failure for attempt in lookup.attempts if attempt.failure is not None)
        for search in root.body_searches:
            if search.node_id in nodes:
                yield from search.failures
                yield from (attempt.failure for attempt in search.attempts if attempt.failure is not None)


def checkpoint_interruption(document: Document) -> ProviderInterruption | None:
    """Inspect terminal failures at the newest boundary, excluding recovered retries."""
    if not document.runs or document.runs[-1].kind != "substage":
        return None
    substage = document.runs[-1].name
    delays = [
        retry_after(failure) or 0
        for failure in _terminal_failures(document, substage)
        if _retryable(
            failure.status_code if isinstance(failure, BodyEvidenceFailure) else failure.upstream_status_code,
            failure.failure_type,
        )
    ]
    return ProviderInterruption(substage, max(delays) or None) if delays else None
