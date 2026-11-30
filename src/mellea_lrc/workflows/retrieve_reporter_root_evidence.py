"""Run or resume exact reporter-root evidence retrieval."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Protocol

from mellea_lrc.courtlistener import (
    CourtListenerCitationLookup,
    CourtListenerClient,
    CourtListenerDocket,
    CourtListenerError,
)
from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.fields.court import Court, court_id_if_unique
from mellea_lrc.model.citations.full_reporter import FullReporterCitation
from mellea_lrc.model.citations.reporter_lookup import (
    REPORTER_LOOKUP_CANDIDATE_LIMIT,
    ReporterExactCandidateDocket,
    ReporterExactDocket,
    ReporterExactLookup,
    ReporterExactLookupOutcome,
    ReporterExactLookupQuery,
)
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.grow_roots import Checkpoint

CLUSTER_RETRIEVAL = "validate_roots_citation_identity.lookup_reporter_roots.retrieve_clusters"
DOCKET_RETRIEVAL = "validate_roots_citation_identity.lookup_reporter_roots.retrieve_dockets"
_ROOT_GROUPING = "grow_roots.form_root_groups.form_roots"


class ReporterLookupClient(Protocol):
    """The exact reporter-citation endpoint."""

    def lookup_citation(self, volume: str, reporter: str, page: str) -> CourtListenerCitationLookup: ...


class ReporterDocketClient(Protocol):
    """The linked docket endpoint."""

    def get_docket(self, docket_id: str) -> CourtListenerDocket | None: ...


class ReporterEvidenceClient(ReporterLookupClient, ReporterDocketClient, Protocol):
    """The two CourtListener endpoints used to prepare reporter evidence."""


def retrieve_reporter_root_evidence(
    document: Document,
    *,
    client: ReporterEvidenceClient | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Save cluster and docket checkpoints for later identity comparisons."""
    if document._pending_substages():
        raise ValueError("Resume reporter retrieval from a completed substage checkpoint")
    if DOCKET_RETRIEVAL in document.substage_runs and (
        CLUSTER_RETRIEVAL not in document.substage_runs
        or document.substage_runs.index(DOCKET_RETRIEVAL) < document.substage_runs.index(CLUSTER_RETRIEVAL)
    ):
        raise ValueError("Reporter cluster lookup must precede linked docket retrieval")
    if CLUSTER_RETRIEVAL not in document.substage_runs:
        document = retrieve_reporter_root_clusters(document, client=client)
        if checkpoint is not None:
            checkpoint(document)
    if DOCKET_RETRIEVAL not in document.substage_runs:
        document = retrieve_reporter_root_dockets(document, client=client)
        if checkpoint is not None:
            checkpoint(document)
    return document


def retrieve_reporter_root_clusters(
    document: Document, *, client: ReporterLookupClient | None = None
) -> Document:
    """Commit exact lookup evidence without making an identity judgment."""
    if CLUSTER_RETRIEVAL in document.substage_runs:
        raise ValueError(f"Substage already completed: {CLUSTER_RETRIEVAL}")
    if _ROOT_GROUPING not in document.substage_runs or document._pending_substages():
        raise ValueError("Start exact reporter lookup from a completed root-grouping checkpoint")

    with ExitStack() as stack:
        for root in document.roots:
            if not isinstance(root, FullReporterCitation):
                continue
            recorded = root.record(CLUSTER_RETRIEVAL)
            reading = root.locator[-1]
            if not reading.normalizable:
                result = ReporterExactLookup(
                    node_id=recorded.nodes[-1].id, outcome=ReporterExactLookupOutcome.UNNORMALIZABLE
                )
            else:
                locator = reading.get_normalized()
                query = ReporterExactLookupQuery(
                    volume=locator.volume, edition=locator.edition, page=locator.page
                )
                if client is None:
                    service = CourtListenerClient()
                    stack.callback(service.session.close)
                    client = service
                response = client.lookup_citation(str(query.volume), query.edition, query.page)
                if response.status not in {200, 300, 400, 404}:
                    raise CourtListenerError(
                        f"CourtListener citation lookup returned item status {response.status}",
                        failure_type="upstream_item_error",
                        upstream_status_code=response.status,
                        retryable=response.status == 429 or response.status >= 500,
                    )
                result = ReporterExactLookup(
                    node_id=recorded.nodes[-1].id,
                    outcome=ReporterExactLookupOutcome.from_candidate_count(len(response.clusters)),
                    query=query,
                    response=response,
                )
            document = document.replace_citation(recorded.with_reporter_exact_lookup(result))
    return document.complete_substage(CLUSTER_RETRIEVAL)


def _candidate_court_id(*values: str | None) -> str | None:
    """Resolve supplied CourtListener IDs, links, or citation labels to one court."""
    ids = set()
    for value in values:
        if not value:
            continue
        if "/courts/" in value:
            value = value.rstrip("/").rsplit("/", maxsplit=1)[-1]
        try:
            ids.add(Court.from_id(value).id)
        except ValueError:
            if mapped := court_id_if_unique(value):
                ids.add(mapped)
    return next(iter(ids)) if len(ids) == 1 else None


def _get_linked_docket(client: ReporterDocketClient, docket_id: str) -> CourtListenerDocket | None:
    try:
        return client.get_docket(docket_id)
    except CourtListenerError as exc:
        if exc.failure_type == "upstream_not_found" and exc.upstream_status_code == 404:
            return None
        raise


def retrieve_reporter_root_dockets(
    document: Document, *, client: ReporterDocketClient | None = None
) -> Document:
    """Save docket responses for candidates lacking usable court metadata."""
    if DOCKET_RETRIEVAL in document.substage_runs:
        raise ValueError(f"Substage already completed: {DOCKET_RETRIEVAL}")
    if CLUSTER_RETRIEVAL not in document.substage_runs or document._pending_substages():
        raise ValueError("Retrieve reporter clusters before linked docket evidence")

    docket_cache: dict[str, CourtListenerDocket | None] = {}
    with ExitStack() as stack:
        for root in document.roots:
            if not isinstance(root, FullReporterCitation):
                continue
            lookup = root.reporter_exact_lookup
            if lookup is None:
                raise ValueError("Reporter root is missing its saved exact lookup")
            clusters = lookup.response.clusters if lookup.response is not None else ()
            if not clusters or len(clusters) >= REPORTER_LOOKUP_CANDIDATE_LIMIT:
                continue
            if current_reading(root.court) is None:
                continue
            recorded = root
            for index, cluster in enumerate(clusters):
                docket_id = cluster.docket_id
                if not docket_id or _candidate_court_id(cluster.court_id, cluster.court) is not None:
                    continue
                if docket_id not in docket_cache:
                    if client is None:
                        service = CourtListenerClient()
                        stack.callback(service.session.close)
                        client = service
                    docket_cache[docket_id] = _get_linked_docket(client, docket_id)
                if recorded is root:
                    recorded = root.record(DOCKET_RETRIEVAL)
                if len(clusters) == 1:
                    result = ReporterExactDocket(
                        node_id=recorded.nodes[-1].id, docket_id=docket_id, response=docket_cache[docket_id]
                    )
                    recorded = recorded.with_reporter_exact_docket(result)
                else:
                    candidate = ReporterExactCandidateDocket(
                        node_id=recorded.nodes[-1].id,
                        candidate_index=index,
                        docket_id=docket_id,
                        response=docket_cache[docket_id],
                    )
                    recorded = recorded.with_reporter_exact_candidate_docket(candidate)
            if recorded is not root:
                document = document.replace_citation(recorded)
    return document.complete_substage(DOCKET_RETRIEVAL)
