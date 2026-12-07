"""Record bounded, replayable locator search evidence for unresolved roots."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from datetime import date

from mellea_lrc.courtlistener import CourtListenerClient
from mellea_lrc.govinfo import GovInfoClient
from mellea_lrc.model.citations.body_evidence import (
    BODY_SUBSTAGES,
    BodyEvidenceFailure,
    BodySearch,
    BodySource,
)
from mellea_lrc.model.citations.judgments import IdentityVerdict
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.body_search.common import locator_text, quota_exhausted
from mellea_lrc.workflows.body_search.courtlistener import CourtListenerBodyClient, search_courtlistener_body
from mellea_lrc.workflows.body_search.govinfo import GovInfoBodyClient, search_govinfo_body
from mellea_lrc.workflows.grow_roots import Checkpoint

_ROOTS = "grow_roots.form_root_groups.form_roots"
_OPEN_VERDICTS = {IdentityVerdict.UNDETERMINED, IdentityVerdict.PARTIALLY_CORROBORATED}
_BODY_RUNS = tuple(BODY_SUBSTAGES.values())


def retrieve_locator_body_evidence(
    document: Document,
    *,
    retrospective_date: date | None = None,
    courtlistener_client: CourtListenerBodyClient | None = None,
    govinfo_client: GovInfoBodyClient | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Fetch or resume evidence at the three provider-specific boundaries.

    Raw pages remain part of the search history. Any subsequent reviewer
    should consume only the typed ``BodySearch.evidence`` excerpts.
    """
    if _ROOTS not in document.substage_runs or document._pending_substages():
        raise ValueError("Start body evidence retrieval from a completed root checkpoint")
    completed = tuple(name for name in document.substage_runs if name in _BODY_RUNS)
    if completed != _BODY_RUNS[: len(completed)]:
        raise ValueError("Body evidence must resume from an ordered provider checkpoint")
    if any(
        search.retrospective_date != retrospective_date
        for citation in document.full_locators
        for search in citation.body_searches
    ):
        raise ValueError("Saved body search cutoff differs; rewind before changing it")

    with ExitStack() as stack:

        def fetch(source: BodySource, locator: str, node_id: str) -> BodySearch:
            nonlocal courtlistener_client, govinfo_client
            if source is BodySource.GOVINFO_OPINION:
                if govinfo_client is None:
                    service = GovInfoClient()
                    stack.callback(service.close)
                    govinfo_client = service
                return search_govinfo_body(
                    govinfo_client,
                    locator=locator,
                    node_id=node_id,
                    source_text=document.text,
                    cutoff=retrospective_date,
                )
            if courtlistener_client is None:
                service = CourtListenerClient()
                stack.callback(service.session.close)
                courtlistener_client = service
            return search_courtlistener_body(
                courtlistener_client,
                source=source,
                locator=locator,
                node_id=node_id,
                source_text=document.text,
                cutoff=retrospective_date,
            )

        for source, substage in BODY_SUBSTAGES.items():
            if substage in completed:
                continue
            document = _retrieve_source(document, source, substage, retrospective_date, fetch)
            if checkpoint is not None:
                checkpoint(document)
    return document


def _retrieve_source(
    document: Document,
    source: BodySource,
    substage: str,
    cutoff: date | None,
    fetch: Callable[[BodySource, str, str], BodySearch],
) -> Document:
    # CourtListener's opinion and RECAP routes share a provider quota.
    cooldown = _saved_quota(document, source)
    for root in document.roots:
        if root.identity_judgments and root.identity_judgments[-1].verdict not in _OPEN_VERDICTS:
            continue
        recorded = root.record(substage)
        node_id = recorded.nodes[-1].id
        if cooldown is not None:
            result = BodySearch(
                node_id=node_id,
                source=source,
                retrospective_date=cutoff,
                failures=(
                    BodyEvidenceFailure(
                        failure_type="deferred_by_cooldown",
                        message="An earlier request reached a provider cooldown",
                        status_code=cooldown.status_code,
                        retry_after_seconds=cooldown.retry_after_seconds,
                    ),
                ),
            )
        else:
            try:
                locator = locator_text(root)
            except ValueError:
                locator = ""
            if locator:
                result = fetch(source, locator, node_id)
                cooldown = _search_quota(result)
            else:
                result = BodySearch(
                    node_id=node_id,
                    source=source,
                    retrospective_date=cutoff,
                    failures=(
                        BodyEvidenceFailure(
                            failure_type="unsearchable_locator",
                            message="The citation has no searchable locator",
                        ),
                    ),
                )
        document = document.replace_citation(recorded.with_body_search(result))
    return document.complete_substage(substage)


def _search_quota(search: BodySearch) -> BodyEvidenceFailure | None:
    return next(
        (
            failure
            for failure in (*search.failures, *(item.failure for item in search.attempts))
            if quota_exhausted(failure)
        ),
        None,
    )


def _saved_quota(document: Document, source: BodySource) -> BodyEvidenceFailure | None:
    govinfo = source is BodySource.GOVINFO_OPINION
    return next(
        (
            failure
            for root in document.roots
            for search in root.body_searches
            if (search.source is BodySource.GOVINFO_OPINION) == govinfo
            if (failure := _search_quota(search)) is not None
        ),
        None,
    )
