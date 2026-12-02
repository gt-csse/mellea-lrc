"""Exercise replayable rule comparisons against saved reporter candidates."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from mellea_lrc.courtlistener import (
    CourtListenerCitationLookup,
    CourtListenerDocket,
    CourtListenerOpinionCluster,
    CourtListenerOpinionClusterCitation,
    normalize_citation_lookup_payload,
)
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.judgments import IdentityVerdict, MatchResult
from mellea_lrc.model.citations.reporter_lookup import (
    REPORTER_LOOKUP_CANDIDATE_LIMIT,
    ReporterExactAmbiguityOutcome,
)
from mellea_lrc.workflows import grow_roots, retrieve_reporter_root_evidence
from mellea_lrc.workflows.judge_reporter_roots_rule import judge_reporter_roots_rule


class _Client:
    def __init__(self, lookup, dockets=None):
        self.lookup = lookup
        self.dockets = dockets or {}

    def lookup_citation(self, volume, reporter, page):
        assert (volume, reporter, page) == ("123", "F.3d", "456")
        return self.lookup

    def get_docket(self, docket_id):
        return self.dockets[docket_id]


def _document(text="Alpha Co. v. Beta, 123 F.3d 456 (2d Cir. 2000)."):
    return grow_roots(
        Document.from_preprocessed(
            PreprocessedDocument(
                text=text,
                source_metadata=SourceMetadata(path="filing.txt"),
                preprocessing_metadata=PreprocessingMetadata(),
            )
        )
    )


def _evidence(*candidates, dockets=None, document=None):
    lookup = CourtListenerCitationLookup(
        citation="123 F.3d 456",
        status=200 if len(candidates) == 1 else 300 if candidates else 404,
        clusters=candidates,
    )
    return retrieve_reporter_root_evidence(document or _document(), client=_Client(lookup, dockets))


def test_unique_rule_uses_full_caption_and_links_to_saved_field_readings():
    lookup = normalize_citation_lookup_payload(
        [
            {
                "citation": "123 F.3d 456",
                "status": 200,
                "clusters": [
                    {
                        "id": 17,
                        "caseName": "Alpha",
                        "caseNameFull": "Alpha Company v. Beta",
                        "docket_id": 29,
                        "date_filed": "2000-04-01",
                    }
                ],
            }
        ]
    )
    assert lookup.clusters[0].case_name_full == "Alpha Company v. Beta"
    evidence = retrieve_reporter_root_evidence(
        _document(), client=_Client(lookup, {"29": CourtListenerDocket(docket_id="29", court_id="ca2")})
    )
    callbacks = []
    judged = judge_reporter_roots_rule(evidence, checkpoint=callbacks.append)
    root = judged.roots[0]
    assert root.identity_judgments[-1].verdict is IdentityVerdict.CORRECT_IDENTITY
    for field in ("case_name", "court", "date"):
        (judgment,) = getattr(root, f"{field}_judgments")
        assert judgment.result is MatchResult.MATCH
        assert judgment.candidate_index == 0
        assert judgment.reading_index == len(getattr(root, field)) - 1
        assert judgment.node_id == root.identity_judgments[-1].node_id

    restored = Document.model_validate_json(judged.model_dump_json())
    assert restored == judged
    assert restored.get_substage(evidence.substage_runs[-1]) == evidence
    first, last = callbacks
    assert restored.get_substage(first.substage_runs[-1]) == first
    callbacks.clear()
    assert judge_reporter_roots_rule(first, checkpoint=callbacks.append) == last
    assert callbacks == [last]
    assert judge_reporter_roots_rule(last) == last

    tampered = judged.model_dump(mode="json")
    tampered["citations"][0]["case_name_judgments"][0]["candidate_index"] = 1
    with pytest.raises(ValidationError, match="beyond the reporter lookup candidates"):
        Document.model_validate(tampered)


def test_ambiguous_rule_keeps_candidate_specific_evidence_and_selects_one_match():
    first = CourtListenerOpinionCluster(case_name="Alpha Company v. Beta", docket_id="1", date_filed="2000")
    second = CourtListenerOpinionCluster(case_name="Alpha Company v. Beta", docket_id="2", date_filed="2000")
    evidence = _evidence(
        first,
        second,
        dockets={
            "1": CourtListenerDocket(docket_id="1", court_id="ca3"),
            "2": CourtListenerDocket(docket_id="2", court_id="ca2"),
        },
    )
    (root,) = judge_reporter_roots_rule(evidence).roots
    assert [j.result for j in root.court_judgments] == [MatchResult.MISMATCH, MatchResult.MATCH]
    assert [j.candidate_index for j in root.court_judgments] == [0, 1]
    resolution = root.reporter_exact_ambiguity_resolution
    assert resolution.outcome is ReporterExactAmbiguityOutcome.UNIQUE_RULE_MATCH
    assert resolution.passing_candidate_indices == (1,)
    assert resolution.selected_candidate_index == 1
    assert root.identity_judgments[-1].verdict is IdentityVerdict.CORRECT_IDENTITY


@pytest.mark.parametrize("passing", [(), (0, 1)])
def test_ambiguous_rule_leaves_zero_or_multiple_qualifying_candidates_unresolved(passing):
    name = "Alpha Company v. Beta" if passing else "Alpha Company v. Gamma"
    evidence = _evidence(
        CourtListenerOpinionCluster(cluster_id="1", case_name=name, court="2d Cir."),
        CourtListenerOpinionCluster(cluster_id="2", case_name=name, court_id="ca2"),
    )
    (root,) = judge_reporter_roots_rule(evidence).roots
    resolution = root.reporter_exact_ambiguity_resolution
    assert resolution.outcome is ReporterExactAmbiguityOutcome.NO_UNIQUE_RULE_MATCH
    assert resolution.passing_candidate_indices == passing
    assert resolution.selected_candidate_index is None
    assert root.identity_judgments == ()


def test_listed_locator_conflict_and_missing_name_prevent_rule_confirmation():
    candidate = CourtListenerOpinionCluster(case_name="Alpha Company v. Beta", court_id="ca2")
    conflict = CourtListenerOpinionClusterCitation(volume="123", reporter="F.3d", page="457")
    (wrong_locator,) = judge_reporter_roots_rule(_evidence(replace(candidate, citations=(conflict,)))).roots
    assert wrong_locator.case_name_judgments[0].result is MatchResult.MATCH
    assert wrong_locator.identity_judgments == ()
    (absent_name,) = judge_reporter_roots_rule(
        _evidence(candidate, document=_document("See 123 F.3d 456."))
    ).roots
    assert absent_name.identity_judgments == ()

    unreadable = CourtListenerOpinionClusterCitation(volume="123", reporter="?", page="457")
    (only_unreadable,) = judge_reporter_roots_rule(
        _evidence(replace(candidate, citations=(unreadable,)))
    ).roots
    assert only_unreadable.identity_judgments[-1].verdict is IdentityVerdict.CORRECT_IDENTITY


def test_large_and_missing_candidate_sets_have_separate_outcomes():
    many = tuple(
        CourtListenerOpinionCluster(cluster_id=str(i)) for i in range(REPORTER_LOOKUP_CANDIDATE_LIMIT)
    )
    (oversized,) = judge_reporter_roots_rule(_evidence(*many)).roots
    assert (
        oversized.reporter_exact_ambiguity_resolution.outcome
        is ReporterExactAmbiguityOutcome.CANDIDATE_LIMIT_EXCEEDED
    )
    assert oversized.case_name_judgments == oversized.identity_judgments == ()
    (missing,) = judge_reporter_roots_rule(_evidence()).roots
    assert missing.reporter_exact_ambiguity_resolution is None
    assert missing.case_name_judgments == missing.identity_judgments == ()


def test_rule_stage_requires_completed_retrieval_and_commits_empty_substages():
    document = _document("No citations here.")
    with pytest.raises(ValueError, match="Retrieve reporter clusters"):
        judge_reporter_roots_rule(document)
    evidence = _evidence(document=document)
    result = judge_reporter_roots_rule(evidence)
    assert result.roots == ()
    assert len(result.substage_runs) == len(evidence.substage_runs) + 2
