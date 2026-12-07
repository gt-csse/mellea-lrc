"""Shared source-span, date, and retry handling for fetched bodies."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping
from datetime import date
from math import isfinite
from typing import TypeVar

from pydantic import JsonValue
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from mellea_lrc.courtlistener import CourtListenerError
from mellea_lrc.govinfo import GovInfoError
from mellea_lrc.matching.review_grounding import quote_matches
from mellea_lrc.model.citations import FullCitationVariant, FullDocketCitation
from mellea_lrc.model.citations.body_evidence import BodyEvidence, BodyEvidenceFailure
from mellea_lrc.model.span import Span

_Response = TypeVar("_Response")
_MAX_RETRIES = 2
_MAX_WAIT_SECONDS = 60.0
_BEFORE_CHARS = 2000
_AFTER_CHARS = 600
_MAX_EXCERPTS = 3
_BODY_SIMILARITY = 90.0
_SOURCE_COPY_SIMILARITY = 98.0
_NON_WHITESPACE = re.compile(r"\S")
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def locator_text(root: FullCitationVariant) -> str:
    """Use the filing's current locator for a third-party search."""
    reading = root.locator[-1]
    if isinstance(root, FullDocketCitation):
        return reading.get_normalized().docket_number.strip()
    return " ".join(reading.quote.split())


def issue_date(value: object) -> date | None:
    """Accept calendar dates or timestamps with an unambiguous calendar date."""
    if isinstance(value, str) and re.match(r"^\d{4}-\d{2}-\d{2}(?:$|T)", value):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            pass
    return None


def dated_evidence(
    fields: tuple[tuple[str, object], ...], cutoff: date | None, body_id: str
) -> tuple[date | None, str | None, BodyEvidenceFailure | None]:
    """Resolve the date from the supplied precise, source-specific fields."""
    for basis, value in fields:
        if (issued := issue_date(value)) is not None:
            if cutoff is not None and issued > cutoff:
                return (
                    issued,
                    basis,
                    BodyEvidenceFailure(
                        failure_type="ineligible_issue_date",
                        item_id=body_id,
                        message=f"The body date {issued.isoformat()} is after {cutoff.isoformat()}",
                    ),
                )
            return issued, basis, None
    if cutoff is not None:
        return (
            None,
            None,
            BodyEvidenceFailure(
                failure_type="ineligible_issue_date",
                item_id=body_id,
                message="The body has no precise issue date for the retrospective cutoff",
            ),
        )
    return None, None, None


def request_with_retries(
    action: Callable[[], _Response], *, item_id: str | None = None
) -> tuple[_Response | None, BodyEvidenceFailure | None, tuple[BodyEvidenceFailure, ...]]:
    """Retry bounded transients and keep each failure, including cooldowns."""
    retries: list[BodyEvidenceFailure] = []
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return action(), None, tuple(retries)
        except (CourtListenerError, GovInfoError) as error:
            delay = error.retry_after_seconds
            if delay is None and isinstance(error, CourtListenerError):
                detail = error.upstream_detail
                if isinstance(detail, str):
                    try:
                        detail = json.loads(detail)
                    except ValueError:
                        detail = None
                if isinstance(detail, Mapping):
                    value = detail.get("retry_after_seconds")
                    if type(value) in {int, float} and isfinite(value) and value >= 0:
                        delay = float(value)
            status = error.upstream_status_code
            failure = BodyEvidenceFailure(
                failure_type=error.failure_type,
                message=str(error) or type(error).__name__,
                item_id=item_id,
                status_code=status,
                retry_after_seconds=delay,
            )
            transient = (
                status == 429
                or (status is not None and status >= 500)
                or error.failure_type in {"transport_error", "upstream_timeout", "upstream_request_error"}
            )
            if not transient or attempt == _MAX_RETRIES or (delay is not None and delay > _MAX_WAIT_SECONDS):
                return None, failure, tuple(retries)
            retries.append(failure)
            time.sleep(delay if delay is not None else float(2 ** (attempt + 1)))
    raise AssertionError("Bounded request did not return")


def quota_exhausted(failure: BodyEvidenceFailure | None) -> bool:
    return failure is not None and (failure.status_code == 429 or failure.retry_after_seconds is not None)


def quoted_phrase(value: str) -> str:
    """Make the written locator one escaped search phrase."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _anchor_spans(locator: str, text: str) -> tuple[tuple[int, int], ...]:
    literal = quote_matches(locator, text)
    if literal:
        return tuple(match.span() for match in literal[:_MAX_EXCERPTS])
    # Search the whitespace-free comparison view while retaining the precise
    # positions in the body, including any original layout whitespace.
    needle = "".join(locator.split())
    positions = tuple(match.start() for match in _NON_WHITESPACE.finditer(text))
    comparison = "".join(text[position] for position in positions)
    if not needle or len(comparison) < len(needle):
        return ()
    alignment = fuzz.partial_ratio_alignment(needle, comparison, score_cutoff=_BODY_SIMILARITY)
    if alignment is None:
        return ()
    margin = len(needle) // 10 + 2
    best: tuple[float, int, int] | None = None
    for start in range(
        max(0, alignment.dest_start - margin), min(len(positions), alignment.dest_start + margin + 1)
    ):
        for width in range(max(1, len(needle) - margin), len(needle) + margin + 1):
            end = start + width
            if end > len(positions):
                continue
            first, last = positions[start], positions[end - 1] + 1
            if (first and text[first - 1].isalnum() and text[first].isalnum()) or (
                last < len(text) and text[last - 1].isalnum() and text[last].isalnum()
            ):
                continue
            score = Levenshtein.normalized_similarity(needle, comparison[start:end], score_cutoff=0.90)
            if score >= 0.90 and (best is None or score > best[0]):
                best = (score, first, last)
    return ((best[1], best[2]),) if best is not None else ()


def body_excerpts(
    *,
    body_id: str,
    parent_id: str | None,
    url: str | None,
    body: str,
    source: str,
    locator: str,
    issued_on: date | None,
    date_basis: str | None,
    metadata: dict[str, JsonValue],
) -> tuple[BodyEvidence, ...]:
    """Keep bounded excerpts from independent bodies, with exact source spans."""
    if (
        not body.strip()
        or fuzz.ratio(" ".join(body.split()), " ".join(source.split()), score_cutoff=90) >= 90
    ):
        return ()
    normalized_source = " ".join(_WORDS.findall(source.casefold()))
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    excerpts = []
    for anchor_start, anchor_end in _anchor_spans(locator, body):
        adjacent = body[max(0, anchor_start - 500) : anchor_end + 500]
        copied = " ".join(_WORDS.findall(adjacent.casefold()))
        if (
            len(copied) >= 300
            and fuzz.partial_ratio(copied, normalized_source, score_cutoff=_SOURCE_COPY_SIMILARITY)
            >= _SOURCE_COPY_SIMILARITY
        ):
            return ()
        start = max(0, anchor_start - _BEFORE_CHARS)
        excerpt = body[start : anchor_end + _AFTER_CHARS]
        excerpts.append(
            BodyEvidence(
                body_id=body_id,
                parent_id=parent_id,
                url=url,
                issued_on=issued_on,
                date_basis=date_basis,
                metadata=metadata,
                body_sha256=digest,
                excerpt=excerpt,
                source_offset=start,
                anchor_kind="locator",
                anchor_span=Span(anchor_start - start, anchor_end - start),
            )
        )
    return tuple(excerpts)
