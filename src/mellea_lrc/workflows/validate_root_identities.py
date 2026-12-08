"""Compose native root identity checking with replayable provider checkpoints."""

from __future__ import annotations

from datetime import date
from typing import Protocol

from mellea_lrc.model.citations.body_evidence import BODY_REVIEW, BODY_SUBSTAGES
from mellea_lrc.model.citations.docket_review import COURTLISTENER_REVIEW, GOVINFO_REVIEW
from mellea_lrc.model.citations.reporter_review import AMBIGUOUS_REVIEW, UNIQUE_REVIEW
from mellea_lrc.model.document import Document
from mellea_lrc.workflows.body_search.courtlistener import CourtListenerBodyClient
from mellea_lrc.workflows.body_search.govinfo import GovInfoBodyClient
from mellea_lrc.workflows.grow_roots import Checkpoint
from mellea_lrc.workflows.judge_reporter_roots_rule import (
    AMBIGUOUS_RULE,
    UNIQUE_RULE,
    judge_reporter_roots_rule,
)
from mellea_lrc.workflows.retrieve_docket_root_evidence import SUBSTAGE as COURTLISTENER_DOCKET_EVIDENCE
from mellea_lrc.workflows.retrieve_docket_root_evidence import (
    DocketSearchClient,
    retrieve_docket_root_evidence,
)
from mellea_lrc.workflows.retrieve_govinfo_docket_evidence import SUBSTAGE as GOVINFO_DOCKET_EVIDENCE
from mellea_lrc.workflows.retrieve_govinfo_docket_evidence import (
    GovInfoSearchClient,
    retrieve_govinfo_docket_evidence,
)
from mellea_lrc.workflows.retrieve_locator_body_evidence import retrieve_locator_body_evidence
from mellea_lrc.workflows.retrieve_reporter_root_evidence import (
    CLUSTER_RETRIEVAL,
    DOCKET_RETRIEVAL,
    ReporterEvidenceClient,
    retrieve_reporter_root_evidence,
)
from mellea_lrc.workflows.review_docket_roots import (
    IDENTITY_JUDGMENT,
    DocketReviewer,
    docket_roots_for_govinfo,
    judge_docket_root_identities,
    review_courtlistener_docket_roots,
    review_govinfo_docket_roots,
)
from mellea_lrc.workflows.review_locator_bodies import BodyReviewer, review_locator_bodies
from mellea_lrc.workflows.review_reporter_roots import ReporterReviewer, review_reporter_roots

_ROOT_GROUPING = "grow_roots.form_root_groups.form_roots"
_IDENTITY_RUNS = (
    CLUSTER_RETRIEVAL,
    DOCKET_RETRIEVAL,
    UNIQUE_RULE,
    AMBIGUOUS_RULE,
    UNIQUE_REVIEW,
    AMBIGUOUS_REVIEW,
    COURTLISTENER_DOCKET_EVIDENCE,
    COURTLISTENER_REVIEW,
    GOVINFO_DOCKET_EVIDENCE,
    GOVINFO_REVIEW,
    IDENTITY_JUDGMENT,
    *BODY_SUBSTAGES.values(),
    BODY_REVIEW,
)


class CourtListenerIdentityClient(
    ReporterEvidenceClient, DocketSearchClient, CourtListenerBodyClient, Protocol
):
    """The CourtListener endpoints used by the three identity routes."""


class GovInfoIdentityClient(GovInfoSearchClient, GovInfoBodyClient, Protocol):
    """The GovInfo endpoints used for docket and body evidence."""


async def validate_root_identities(
    document: Document,
    *,
    retrospective_date: date | None = None,
    courtlistener_client: CourtListenerIdentityClient | None = None,
    govinfo_client: GovInfoIdentityClient | None = None,
    reporter_reviewer: ReporterReviewer | None = None,
    docket_reviewer: DocketReviewer | None = None,
    body_reviewer: BodyReviewer | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Resume reporter lookup, docket lookup, and independent-body review in order."""
    completed = tuple(name for name in document.substage_runs if name in _IDENTITY_RUNS)
    if (
        _ROOT_GROUPING not in document.substage_runs
        or completed != _IDENTITY_RUNS[: len(completed)]
        or document._pending_substages()
    ):
        raise ValueError("Resume identity from a completed, ordered root identity checkpoint")
    if any(
        search.retrospective_date != retrospective_date
        for citation in document.full_locators
        for search in citation.body_searches
    ):
        raise ValueError("Saved body search cutoff differs; rewind before changing it")
    if BODY_REVIEW in completed:
        return document

    document = retrieve_reporter_root_evidence(document, client=courtlistener_client, checkpoint=checkpoint)
    document = judge_reporter_roots_rule(document, checkpoint=checkpoint)
    document = await review_reporter_roots(document, reviewer=reporter_reviewer, checkpoint=checkpoint)
    document = retrieve_docket_root_evidence(document, client=courtlistener_client, checkpoint=checkpoint)
    document = await review_courtlistener_docket_roots(
        document, reviewer=docket_reviewer, checkpoint=checkpoint
    )
    fallback_roots = docket_roots_for_govinfo(document)
    document = retrieve_govinfo_docket_evidence(
        document, root_ids=fallback_roots, client=govinfo_client, checkpoint=checkpoint
    )
    document = await review_govinfo_docket_roots(document, reviewer=docket_reviewer, checkpoint=checkpoint)
    document = judge_docket_root_identities(document, checkpoint=checkpoint)
    document = retrieve_locator_body_evidence(
        document,
        retrospective_date=retrospective_date,
        courtlistener_client=courtlistener_client,
        govinfo_client=govinfo_client,
        checkpoint=checkpoint,
    )
    return await review_locator_bodies(document, reviewer=body_reviewer, checkpoint=checkpoint)
