"""Retrieve the original CourtListener writings for admitted reporter roots."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from typing import Protocol

from mellea_lrc.courtlistener import CourtListenerClient, CourtListenerError, CourtListenerOpinion
from mellea_lrc.model.citations import FullReporterCitation
from mellea_lrc.model.citations.reporter_opinion import REPORTER_OPINION_RETRIEVAL as SUBSTAGE
from mellea_lrc.model.citations.reporter_opinion import (
    OpinionRetrievalOutcome,
    ReporterRootOpinionRetrieval,
    RetrievedReporterOpinion,
)
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.judge_reporter_roots_rule import AMBIGUOUS_RULE


class OpinionClient(Protocol):
    """The CourtListener resource call used for each linked opinion."""

    def get_opinion(self, opinion_id: str) -> CourtListenerOpinion: ...


def _get_opinion(client: OpinionClient, opinion_id: str) -> CourtListenerOpinion | None:
    try:
        return client.get_opinion(opinion_id)
    except CourtListenerError as error:
        if error.failure_type == "upstream_not_found" and error.upstream_status_code == 404:
            return None
        raise


def _retrieval_result(
    opinion_id: str, cluster_id: str, response: CourtListenerOpinion | None
) -> RetrievedReporterOpinion:
    if response is None:
        outcome = OpinionRetrievalOutcome.NOT_FOUND
    else:
        outcome = (
            OpinionRetrievalOutcome.RETRIEVED if response.text_field else OpinionRetrievalOutcome.EMPTY_TEXT
        )
    return RetrievedReporterOpinion(
        opinion_id=opinion_id,
        cluster_id=cluster_id,
        outcome=outcome,
        response=response,
    )


def _admitted_sources(
    document: Document,
) -> Iterator[tuple[FullReporterCitation, str, int, str, tuple[str, ...]]]:
    for root in document.roots:
        if not isinstance(root, FullReporterCitation) or not root.identity_judgments:
            continue
        judgment = root.identity_judgments[-1]
        selected = root.selected_reporter_cluster(judgment)
        if selected is None:
            continue
        index, cluster = selected
        cluster_id = cluster.cluster_id
        if cluster_id is None or not (cluster_id.isascii() and cluster_id.isdecimal()):
            continue
        ids = cluster.sub_opinion_ids
        if any(not (item.isascii() and item.isdecimal()) for item in ids):
            raise ValueError("Selected CourtListener subopinion IDs must contain decimal digits")
        yield root, judgment.node_id, index, cluster_id, ids


def retrieve_reporter_root_opinions(
    document: Document,
    *,
    client: OpinionClient | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Save every distinct writing of each confirmed reporter root's selected cluster."""
    if AMBIGUOUS_RULE not in document.substage_runs or document._pending_substages():
        raise ValueError("Start opinion retrieval from a completed reporter identity checkpoint")
    sources = tuple(_admitted_sources(document))
    if SUBSTAGE in document.substage_runs:
        saved = {
            item.id: item.reporter_root_opinion_retrieval.identity_node_id
            for item in document.full_locators
            if isinstance(item, FullReporterCitation) and item.reporter_root_opinion_retrieval is not None
        }
        if saved != {root.id: identity_node for root, identity_node, *_ in sources}:
            raise ValueError("Rewind before opinion retrieval to use changed reporter identity decisions")
        return document

    cache: dict[str, CourtListenerOpinion | None] = {}
    with ExitStack() as stack:
        for root, identity_node, index, cluster_id, ids in sources:
            opinions: list[RetrievedReporterOpinion] = []
            for opinion_id in dict.fromkeys(ids):
                if opinion_id not in cache:
                    if client is None:
                        service = CourtListenerClient()
                        stack.callback(service.session.close)
                        client = service
                    cache[opinion_id] = _get_opinion(client, opinion_id)
                opinions.append(_retrieval_result(opinion_id, cluster_id, cache[opinion_id]))
            recorded = root.record(SUBSTAGE)
            result = ReporterRootOpinionRetrieval(
                node_id=recorded.nodes[-1].id,
                identity_node_id=identity_node,
                candidate_index=index,
                cluster_id=cluster_id,
                sub_opinion_ids=ids,
                opinions=tuple(opinions),
            )
            document = document.replace_citation(recorded.with_reporter_root_opinion_retrieval(result))
    document = document.complete_substage(SUBSTAGE)
    if checkpoint is not None:
        checkpoint(document)
    return document
