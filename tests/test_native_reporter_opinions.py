"""Prepare every distinct opinion of the cluster actually admitted at identity review."""

import asyncio

import pytest
from pydantic import ValidationError

from mellea_lrc.courtlistener import (
    CourtListenerCitationLookup,
    CourtListenerError,
    CourtListenerOpinion,
    CourtListenerOpinionCluster,
)
from mellea_lrc.courtlistener.opinion import normalize_opinion_payload
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.judgments import IdentityBasis, IdentityVerdict
from mellea_lrc.model.citations.reporter_opinion import OpinionRetrievalOutcome
from mellea_lrc.model.citations.reporter_review import ReporterReviewDecision
from mellea_lrc.workflows import grow_roots, retrieve_reporter_root_evidence, retrieve_reporter_root_opinions
from mellea_lrc.workflows.judge_reporter_roots_rule import judge_reporter_roots_rule
from mellea_lrc.workflows.retrieve_reporter_root_opinions import SUBSTAGE
from mellea_lrc.workflows.review_reporter_roots import review_reporter_roots

_SOURCE = "Alpha v. Beta, 123 F.3d 456 (2d Cir. 2000)."


class Client:
    def __init__(self, candidates, opinions):
        self.candidates = candidates
        self.opinions = opinions
        self.opinion_calls = []

    def lookup_citation(self, volume, reporter, page):
        clusters = self.candidates[page]
        return CourtListenerCitationLookup(
            f"{volume} {reporter} {page}", 200 if len(clusters) == 1 else 300, clusters
        )

    def get_opinion(self, opinion_id):
        self.opinion_calls.append(opinion_id)
        opinion = self.opinions[opinion_id]
        if isinstance(opinion, Exception):
            raise opinion
        return opinion


def _rooted(text):
    return grow_roots(
        Document.from_preprocessed(
            PreprocessedDocument(
                text=text,
                source_metadata=SourceMetadata(path="filing.txt"),
                preprocessing_metadata=PreprocessingMetadata(),
            )
        )
    )


def _admitted(client, text=_SOURCE):
    return judge_reporter_roots_rule(retrieve_reporter_root_evidence(_rooted(text), client=client))


def _cluster(cluster_id, *subopinions, name="Alpha v. Beta"):
    return CourtListenerOpinionCluster(
        cluster_id=cluster_id,
        case_name=name,
        court_id="ca2",
        date_filed="2000-03-14",
        sub_opinion_ids=subopinions,
    )


def _opinion(opinion_id, cluster_id="7", *, html="Opinion body", kind="lead", **alternatives):
    return CourtListenerOpinion(
        opinion_id=opinion_id,
        cluster_id=cluster_id,
        opinion_type=kind,
        html_with_citations=html,
        **alternatives,
    )


def test_replays_all_distinct_writings_and_preserves_exact_markup_without_root_pin():
    lead_markup = '<p>Holding <page-number label="461"></page-number> exact text.</p>'
    cluster = _cluster("7", "10", "11", "10")
    client = Client(
        {"456": (cluster,), "457": (cluster,)},
        {
            "10": _opinion("10", html=lead_markup),
            "11": _opinion("11", html="", html_lawbox=" <p>Separate writing.</p>\n", kind="dissent"),
        },
    )
    before = _admitted(client, _SOURCE + " Alpha v. Beta, 123 F.3d 457 (2d Cir. 2000).")
    checkpoints = []

    result = retrieve_reporter_root_opinions(before, client=client, checkpoint=checkpoints.append)

    assert client.opinion_calls == ["10", "11"]
    assert checkpoints == [result]
    assert len(result.roots) == 2
    for root, prior in zip(result.roots, before.roots, strict=True):
        assert root.pin_cite == prior.pin_cite
        assert root.get_pin_cite() is None
        assert root.identity_judgments == prior.identity_judgments
        retrieval = root.reporter_root_opinion_retrieval
        assert retrieval.node_id == root.nodes[-1].id
        assert retrieval.identity_node_id == prior.identity_judgments[-1].node_id
        assert retrieval.candidate_index == 0
        assert retrieval.sub_opinion_ids == ("10", "11", "10")
        lead, dissent = retrieval.opinions
        assert lead.response.html_with_citations == lead_markup
        assert dissent.response.html_lawbox == " <p>Separate writing.</p>\n"
        assert dissent.response.opinion_type == "dissent"
        assert dissent.text_field == "html_lawbox"
        assert {item.outcome for item in retrieval.opinions} == {OpinionRetrievalOutcome.RETRIEVED}

    restored = Document.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.get_substage(before.substage_runs[-1]) == before
    assert restored.get_substage(SUBSTAGE) == restored
    assert retrieve_reporter_root_opinions(restored, client=client) == restored
    assert client.opinion_calls == ["10", "11"]

    payload = restored.model_dump(mode="json")
    payload["citations"][0]["reporter_root_opinion_retrieval"]["candidate_index"] = 1
    with pytest.raises(ValidationError, match="preserve the selected cluster"):
        Document.model_validate(payload)


def test_ambiguous_rule_match_uses_the_selected_cluster():
    client = Client(
        {"456": (_cluster("8", "99", name="Gamma v. Delta"), _cluster("7", "10"))},
        {"10": _opinion("10")},
    )
    before = _admitted(client)

    result = retrieve_reporter_root_opinions(before, client=client)

    assert client.opinion_calls == ["10"]
    assert result.roots[0].reporter_root_opinion_retrieval.candidate_index == 1


def test_ambiguous_model_review_uses_the_selected_cluster():
    client = Client(
        {"456": (_cluster("8", "99"), _cluster("7", "10"))},
        {"10": _opinion("10")},
    )
    before = _admitted(client)
    assert not before.roots[0].identity_judgments
    early = retrieve_reporter_root_opinions(before, client=client)

    async def reviewer(_context):
        field = {
            "action": "keep",
            "quote": None,
            "result": "match",
            "reason": "Agrees with selected candidate",
        }
        return ReporterReviewDecision.model_validate(
            {
                "selected_candidate_index": 1,
                "case_name": {
                    **field,
                    "normalized": {"kind": "adversarial", "plaintiff": "Alpha", "defendant": "Beta"},
                },
                "court": field,
                "date": field,
                "reason": "Selected the second saved cluster",
            }
        )

    reviewed_after_early = asyncio.run(review_reporter_roots(early, reviewer=reviewer))
    with pytest.raises(ValueError, match="Rewind before opinion retrieval"):
        retrieve_reporter_root_opinions(reviewed_after_early, client=client)
    assert client.opinion_calls == []

    reviewed = asyncio.run(
        review_reporter_roots(early.get_substage(before.substage_runs[-1]), reviewer=reviewer)
    )
    saved = retrieve_reporter_root_opinions(reviewed, client=client)

    assert client.opinion_calls == ["10"]
    root = saved.roots[0]
    assert root.reporter_root_opinion_retrieval.candidate_index == 1
    assert root.reporter_root_opinion_retrieval.identity_node_id == root.reporter_model_review.node_id


def test_records_missing_and_empty_opinions_separately():
    missing = CourtListenerError("Missing", failure_type="upstream_not_found", upstream_status_code=404)
    client = Client(
        {"456": (_cluster("7", "10", "11"),)},
        {"10": missing, "11": _opinion("11", html=" ", plain_text="\n")},
    )

    result = retrieve_reporter_root_opinions(_admitted(client), client=client)

    not_found, empty = result.roots[0].reporter_root_opinion_retrieval.opinions
    assert not_found.outcome is OpinionRetrievalOutcome.NOT_FOUND
    assert not_found.response is None
    assert empty.outcome is OpinionRetrievalOutcome.EMPTY_TEXT
    assert empty.response is not None


def test_unresolved_and_missing_cluster_ids_have_no_original_opinion_binding():
    client = Client(
        {"456": (_cluster(None),), "457": (_cluster("7", "10", name="Gamma v. Delta"),)},
        {},
    )
    before = _admitted(client, _SOURCE + " Alpha v. Beta, 123 F.3d 457 (2d Cir. 2000).")
    assert before.roots[0].identity_judgments[-1].verdict is IdentityVerdict.CORRECT_IDENTITY
    assert not before.roots[1].identity_judgments

    result = retrieve_reporter_root_opinions(before, client=client)

    assert result.roots == before.roots
    assert result.substage_runs[-1] == SUBSTAGE
    assert client.opinion_calls == []


def test_empty_link_list_is_saved_and_admission_by_third_party_is_skipped():
    client = Client({"456": (_cluster("7", "10"),), "457": (_cluster("8"),)}, {})
    before = _admitted(client, _SOURCE + " Alpha v. Beta, 123 F.3d 457 (2d Cir. 2000).")
    substage = "verify_independent_body"
    original = (
        before.roots[0]
        .record(substage)
        .with_identity_judgment(IdentityVerdict.CORRECT_IDENTITY, basis=IdentityBasis.THIRD_PARTY)
    )
    before = before.replace_citation(original).complete_substage(substage)

    result = retrieve_reporter_root_opinions(before, client=client)

    first, second = result.roots
    assert first.reporter_root_opinion_retrieval is None
    assert second.reporter_root_opinion_retrieval.cluster_id == "8"
    assert second.reporter_root_opinion_retrieval.opinions == ()
    assert client.opinion_calls == []


@pytest.mark.parametrize(
    ("response", "exception", "message"),
    [
        (_opinion("11"), ValidationError, "ID must match the requested opinion"),
        (_opinion("10", cluster_id="8"), ValidationError, "must belong to the selected cluster"),
        (
            CourtListenerError("Busy", failure_type="api_limit", upstream_status_code=429, retryable=True),
            CourtListenerError,
            "Busy",
        ),
    ],
)
def test_provider_failures_do_not_commit_an_unavailable_opinion(response, exception, message):
    client = Client({"456": (_cluster("7", "10"),)}, {"10": response})
    before = _admitted(client)
    checkpoints = []

    with pytest.raises(exception, match=message):
        retrieve_reporter_root_opinions(before, client=client, checkpoint=checkpoints.append)

    assert checkpoints == []
    assert before.roots[0].reporter_root_opinion_retrieval is None


def test_kinds_and_opinion_text_formats_survive_transport_normalization():
    source = {
        "id": 10,
        "cluster": "/api/rest/v4/clusters/7/",
        "type": "dissent",
        "ordering_key": 2,
        "html_with_citations": None,
        "html": "\n<p>Alternate written opinion</p>",
        "plain_text": "Alternate source text",
    }

    opinion = normalize_opinion_payload(source)

    assert opinion.cluster_id == "7"
    assert opinion.opinion_type == "dissent"
    assert opinion.ordering_key == 2
    assert opinion.html_with_citations == ""
    assert opinion.html == source["html"]
    assert opinion.plain_text == source["plain_text"]
    assert opinion.text_field == "html"


def test_retrieval_requires_completed_reporter_identity_and_decimal_opinion_ids():
    with pytest.raises(ValueError, match="completed reporter identity checkpoint"):
        retrieve_reporter_root_opinions(_rooted(_SOURCE))

    client = Client({"456": (_cluster("7", "path/10"),)}, {})
    with pytest.raises(ValueError, match="must contain decimal digits"):
        retrieve_reporter_root_opinions(_admitted(client), client=client)
    assert client.opinion_calls == []
