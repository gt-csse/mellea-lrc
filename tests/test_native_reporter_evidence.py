"""Test native exact reporter lookup against a local CourtListener fixture."""

import pytest
from pydantic import ValidationError

from mellea_lrc.courtlistener import (
    CourtListenerCitationLookup,
    CourtListenerDocket,
    CourtListenerError,
    CourtListenerOpinionCluster,
    CourtListenerOpinionClusterCitation,
)
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.reporter_lookup import (
    REPORTER_LOOKUP_CANDIDATE_LIMIT,
    ReporterExactLookupOutcome,
)
from mellea_lrc.workflows import grow_roots, retrieve_reporter_root_evidence
from mellea_lrc.workflows.retrieve_reporter_root_evidence import (
    CLUSTER_RETRIEVAL,
    DOCKET_RETRIEVAL,
    retrieve_reporter_root_dockets,
)


def _document(text):
    return Document.from_preprocessed(
        PreprocessedDocument(
            text=text,
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
        )
    )


def _lookup(*clusters, status=200):
    return CourtListenerCitationLookup(citation="123 F.3d 456", status=status, clusters=clusters)


class _Client:
    def __init__(self, lookups=None, dockets=None):
        self.lookups = lookups or {}
        self.dockets = dockets or {}
        self.lookup_calls = []
        self.docket_calls = []

    def lookup_citation(self, volume, reporter, page):
        self.lookup_calls.append((volume, reporter, page))
        return self.lookups[page]

    def get_docket(self, docket_id):
        self.docket_calls.append(docket_id)
        response = self.dockets[docket_id]
        if isinstance(response, CourtListenerError):
            raise response
        return response


def test_reporter_evidence_is_root_local_and_replays_both_checkpoints():
    initial = grow_roots(
        _document(
            "Alpha v. Beta, 123 F.3d 456, 459 (2d Cir. 2000). Later, 123 F.3d 456. "
            "Smith v. Jones, No. 1:24-cv-00123, ECF No. 113 (D. Ariz. 2024)."
        )
    )
    cluster = CourtListenerOpinionCluster(
        cluster_id="7",
        docket_id="9",
        citations=(CourtListenerOpinionClusterCitation(volume="123", reporter="F.3d", page="456"),),
    )
    docket = CourtListenerDocket(docket_id="9", court_id="ca2")
    client = _Client({"456": _lookup(cluster)}, {"9": docket})
    checkpoints = []
    result = retrieve_reporter_root_evidence(initial, client=client, checkpoint=checkpoints.append)

    assert client.lookup_calls == [("123", "F.3d", "456")]
    assert client.docket_calls == ["9"]
    root, reference, docket_reference = result.full_locators
    assert root.reporter_exact_lookup.outcome is ReporterExactLookupOutcome.UNIQUE
    assert root.reporter_exact_lookup.response.clusters == (cluster,)
    assert root.reporter_exact_docket.response == docket
    assert reference.reporter_exact_lookup is None
    assert docket_reference == initial.full_locators[2]

    saved = Document.model_validate_json(result.model_dump_json())
    assert saved == result
    lookup_checkpoint, docket_checkpoint = checkpoints
    assert saved.get_stage(initial.stage_runs[-1]) == initial
    assert saved.get_substage(CLUSTER_RETRIEVAL) == lookup_checkpoint
    assert saved.get_substage(DOCKET_RETRIEVAL) == docket_checkpoint
    assert lookup_checkpoint.roots[0].reporter_exact_docket is None
    tampered = saved.model_dump(mode="json")
    tampered["citations"][0]["reporter_exact_lookup"]["query"]["page"] = "459"
    with pytest.raises(ValidationError, match="citation's normalized locator"):
        Document.model_validate(tampered)
    resume_client = _Client(dockets={"9": docket})
    assert retrieve_reporter_root_evidence(lookup_checkpoint, client=resume_client) == saved
    assert resume_client.lookup_calls == []
    assert retrieve_reporter_root_evidence(saved, client=_Client()) == saved


def test_ambiguous_reporter_evidence_keeps_indices_and_fetches_a_shared_docket_once():
    initial = grow_roots(_document("Alpha v. Beta, 123 F.3d 456 (2d Cir. 2000)."))
    clusters = (
        CourtListenerOpinionCluster(cluster_id="7", docket_id="9"),
        CourtListenerOpinionCluster(cluster_id="8", docket_id="9"),
        CourtListenerOpinionCluster(cluster_id="10", docket_id="11", court="/api/rest/v4/courts/ca2/"),
    )
    docket = CourtListenerDocket(docket_id="9", court_id="ca2")
    client = _Client({"456": _lookup(*clusters, status=300)}, {"9": docket})
    saved = retrieve_reporter_root_evidence(initial, client=client)
    root = saved.roots[0]

    assert root.reporter_exact_lookup.outcome is ReporterExactLookupOutcome.AMBIGUOUS
    assert root.reporter_exact_docket is None
    assert client.docket_calls == ["9"]
    assert tuple(item.candidate_index for item in root.reporter_exact_candidate_dockets) == (0, 1)
    assert all(item.response == docket for item in root.reporter_exact_candidate_dockets)
    assert Document.model_validate_json(saved.model_dump_json()) == saved
    assert saved.get_substage(CLUSTER_RETRIEVAL).roots[0].reporter_exact_candidate_dockets == ()


def test_lookup_miss_and_full_candidate_set_are_preserved_without_linked_docket_calls():
    initial = grow_roots(_document("Alpha v. Beta, 123 F.3d 456 (2d Cir. 2000); 999 F.3d 321."))
    many = tuple(
        CourtListenerOpinionCluster(cluster_id=str(index), docket_id=str(index))
        for index in range(REPORTER_LOOKUP_CANDIDATE_LIMIT)
    )
    client = _Client({"456": _lookup(*many, status=300), "321": _lookup(status=404)})
    result = retrieve_reporter_root_evidence(initial, client=client)
    large, missed = result.roots

    assert large.reporter_exact_lookup.response.clusters == many
    assert missed.reporter_exact_lookup.outcome is ReporterExactLookupOutcome.NOT_FOUND
    assert client.docket_calls == []
    assert result.substage_runs[-2:] == (CLUSTER_RETRIEVAL, DOCKET_RETRIEVAL)


def test_provider_failure_leaves_the_prior_checkpoint_reusable():
    initial = grow_roots(_document("Alpha v. Beta, 123 F.3d 456 (2d Cir. 2000)."))
    error = CourtListenerError("Busy", failure_type="upstream_rate_limit", upstream_status_code=429)
    checkpoints = []
    with pytest.raises(CourtListenerError, match="item status 429"):
        retrieve_reporter_root_evidence(
            initial, client=_Client({"456": _lookup(status=429)}), checkpoint=checkpoints.append
        )
    assert checkpoints == []

    lookup = _lookup(CourtListenerOpinionCluster(docket_id="9"))
    client = _Client({"456": lookup}, {"9": error})
    with pytest.raises(CourtListenerError, match="Busy"):
        retrieve_reporter_root_evidence(initial, client=client, checkpoint=checkpoints.append)
    assert len(checkpoints) == 1
    assert checkpoints[0].substage_runs[-1] == CLUSTER_RETRIEVAL
    assert checkpoints[0].roots[0].reporter_exact_docket is None

    missing = CourtListenerError("Missing", failure_type="upstream_not_found", upstream_status_code=404)
    resumed = retrieve_reporter_root_evidence(checkpoints[0], client=_Client(dockets={"9": missing}))
    assert resumed.roots[0].reporter_exact_docket.docket_id == "9"
    assert resumed.roots[0].reporter_exact_docket.response is None


def test_reporter_retrieval_requires_grouping_and_commits_empty_substages():
    initial = _document("No authority is cited here.")
    with pytest.raises(ValueError, match="root-grouping checkpoint"):
        retrieve_reporter_root_evidence(initial, client=_Client())
    grouped = grow_roots(initial)
    with pytest.raises(ValueError, match="Retrieve reporter clusters"):
        retrieve_reporter_root_dockets(grouped, client=_Client())
    result = retrieve_reporter_root_evidence(grouped, client=_Client())
    assert result.substage_runs[-2:] == (CLUSTER_RETRIEVAL, DOCKET_RETRIEVAL)
    assert result.roots == ()


def test_unnormalizable_reporter_is_retained_without_calling_lookup():
    document = grow_roots(_document("See 1 Wash. 2."))
    result = retrieve_reporter_root_evidence(document, client=_Client())
    lookup = result.roots[0].reporter_exact_lookup
    assert lookup.outcome is ReporterExactLookupOutcome.UNNORMALIZABLE
    assert lookup.query is None
    assert lookup.response is None
