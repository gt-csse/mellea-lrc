"""Resolve native occurrence pinpoints and preserve the source-to-opinion trail."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mellea_lrc import llm
from mellea_lrc.courtlistener import (
    CourtListenerCitationLookup,
    CourtListenerOpinion,
    CourtListenerOpinionCluster,
    CourtListenerOpinionClusterCitation,
)
from mellea_lrc.extraction import attribute_short_citations, discover_short_citations
from mellea_lrc.llm.journal import ReviewJournal
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations import IdCitation, ReferenceCitation
from mellea_lrc.model.citations.fields.pin_cite import PinCiteKind
from mellea_lrc.model.citations.reporter_opinion_review import (
    SELECT_REPORTER_OPINIONS,
    ReporterCitationOpinionDecision,
    ReporterOpinionPageChoice,
)
from mellea_lrc.model.citations.reporter_page_resolution import (
    MAX_PINPOINT_LABELS,
    ReporterPageResolutionOutcome,
)
from mellea_lrc.model.span import Span
from mellea_lrc.workflows import (
    grow_roots,
    index_reporter_root_opinion_pages,
    resolve_reporter_citation_pages,
    retrieve_reporter_root_evidence,
    retrieve_reporter_root_opinions,
)
from mellea_lrc.workflows.index_reporter_root_opinion_pages import SUBSTAGE as INDEX
from mellea_lrc.workflows.judge_reporter_roots_rule import judge_reporter_roots_rule
from mellea_lrc.workflows.resolve_reporter_citation_pages import SUBSTAGE
from mellea_lrc.workflows.select_reporter_citation_opinions import (
    MelleaReporterCitationOpinionReviewer,
    select_reporter_citation_opinions,
)

_SOURCE = "Alpha v. Beta, 550 U.S. 544, 546 (2007)."


def _pages(*labels, volume="550", edition="U.S."):
    return "".join(
        f'<page-number label="{label}" volume="{volume}" edition="{edition}">{label}</page-number>'
        f"Writing on page {label}. "
        for label in labels
    )


class _OpinionClient:
    def __init__(self, writings):
        self.writings = writings

    def lookup_citation(self, volume, reporter, page):
        citation = f"{volume} {reporter} {page}"
        cluster = CourtListenerOpinionCluster(
            cluster_id="1",
            case_name="Alpha v. Beta",
            date_filed="2007",
            court_id="scotus",
            citations=(CourtListenerOpinionClusterCitation(volume, reporter, page),),
            sub_opinion_ids=tuple(self.writings),
        )
        return CourtListenerCitationLookup(citation, 200, (cluster,))

    def get_opinion(self, identifier):
        return CourtListenerOpinion(
            opinion_id=identifier,
            cluster_id="1",
            opinion_type="lead" if identifier == "20" else "dissent",
            html_with_citations=self.writings[identifier],
        )


def _document(text):
    return Document.from_preprocessed(
        PreprocessedDocument(
            text=text,
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
        )
    )


def _indexed(text, *, writings=None, leaves=True):
    client = _OpinionClient(writings if writings is not None else {"20": _pages("546"), "21": _pages("547")})
    rooted = grow_roots(_document(text))
    compared = judge_reporter_roots_rule(retrieve_reporter_root_evidence(rooted, client=client))
    if leaves:
        compared = attribute_short_citations(discover_short_citations(compared))
    retrieved = retrieve_reporter_root_opinions(compared, client=client)
    return index_reporter_root_opinion_pages(retrieved)


def _resolution(citation):
    return citation.reporter_page_resolutions[-1]


def test_root_and_leaf_use_their_own_pinpoints_and_id_inherits_the_immediate_leaf():
    source = _SOURCE + " Alpha, 550 U.S. at 547. Id. Ibid."
    before = _indexed(source)
    after = resolve_reporter_citation_pages(before)
    root, short, id_leaf, ibid_leaf = after.citations

    assert len(after.roots) == 1
    assert _resolution(root).pages[0].candidates[0].opinion_id == "20"
    assert _resolution(short).pages[0].candidates[0].opinion_id == "21"
    assert _resolution(short).locator_citation_id == short.id
    assert _resolution(short).pin_citation_id == short.id
    for leaf in (id_leaf, ibid_leaf):
        decision = _resolution(leaf)
        assert decision.outcome is ReporterPageResolutionOutcome.RESOLVED
        assert decision.locator_citation_id == short.id
        assert decision.pin_citation_id == short.id
        assert decision.pin_reading_index == 0
        assert decision.pages[0].label == 547
        assert leaf.pin_cite is None
    for prior, current in zip(before.citations, after.citations, strict=True):
        assert current.pin_cite == prior.pin_cite
        assert current.root_id == prior.root_id
    assert root.identity_judgments == before.roots[0].identity_judgments


def test_named_reference_uses_root_locator_and_its_own_pinpoint():
    indexed = _indexed(_SOURCE + " Alpha at 547. Id.")
    resolved = resolve_reporter_citation_pages(indexed)
    root, named, reference = resolved.citations
    assert isinstance(named, ReferenceCitation)
    assert isinstance(reference, IdCitation)
    for leaf in (named, reference):
        decision = _resolution(leaf)
        assert decision.outcome is ReporterPageResolutionOutcome.RESOLVED
        assert decision.locator_citation_id == root.id
        assert decision.pin_citation_id == named.id
        assert decision.pages[0].label == 547


def test_range_preserves_each_writing_and_full_reporters_need_no_leaves():
    before = _indexed("Alpha v. Beta, 550 U.S. 544, 546-47 (2007).", leaves=False)
    after = resolve_reporter_citation_pages(before)
    result = _resolution(after.roots[0])

    assert not after.short_citations
    assert result.outcome is ReporterPageResolutionOutcome.RESOLVED
    assert [page.label for page in result.pages] == [546, 547]
    assert [page.candidates[0].opinion_id for page in result.pages] == ["20", "21"]
    assert result.pin_citation_id == after.roots[0].id


def test_shared_page_retains_all_writings_without_priority():
    before = _indexed(_SOURCE, writings={"20": _pages("546"), "21": _pages("546")})
    result = _resolution(resolve_reporter_citation_pages(before).roots[0])

    assert result.outcome is ReporterPageResolutionOutcome.AMBIGUOUS
    assert [page.opinion_id for page in result.pages[0].candidates] == ["20", "21"]


def test_unknown_page_namespace_stays_unconfirmed_even_with_one_writing():
    bare = '<span class="star-pagination">*546</span>A page with unknown pagination.'
    # This marker is below the only saved ordinary reporter's first page.
    before = _indexed(_SOURCE.replace("546", "500"), writings={"20": bare.replace("546", "500")})
    result = _resolution(resolve_reporter_citation_pages(before).roots[0])

    assert result.outcome is ReporterPageResolutionOutcome.AMBIGUOUS
    assert result.pages[0].candidates[0].pagination_confirmed is False


@pytest.mark.parametrize(("volume", "edition"), [("551", "U.S."), ("550", "S. Ct.")])
def test_known_other_namespace_is_unlocated(volume, edition):
    before = _indexed(_SOURCE, writings={"20": _pages("546", volume=volume, edition=edition)})
    result = _resolution(resolve_reporter_citation_pages(before).roots[0])

    assert result.outcome is ReporterPageResolutionOutcome.UNLOCATED
    assert result.pages[0].candidates == ()


def test_star_targets_exclude_ordinary_pages_of_the_same_number():
    source = _SOURCE.replace("546", "*546")
    star = (
        '<span class="star-pagination" data-kind="star" volume="550" edition="U.S.">*546</span>Star source.'
    )
    before = _indexed(source, writings={"20": _pages("546"), "21": star})
    result = _resolution(resolve_reporter_citation_pages(before).roots[0])

    assert result.pages[0].kind is PinCiteKind.STAR
    assert [candidate.opinion_id for candidate in result.pages[0].candidates] == ["21"]


def test_statute_breaks_id_pin_inheritance_even_when_an_attachment_exists():
    before = _indexed(_SOURCE + " 42 U.S.C. § 1983. Id.")
    (leaf,) = before.short_citations
    root = before.roots[0]
    stage = "record_id_review_attachment"
    attached = leaf.record(stage).with_attribution((root.id,), "Reviewed attachment", root_id=root.id)
    before = before.replace_citation(attached).complete_substage(stage)
    after = resolve_reporter_citation_pages(before)

    resolution = _resolution(after.short_citations[0])
    assert resolution.outcome is ReporterPageResolutionOutcome.NO_PIN
    assert resolution.pin_citation_id is None


def test_unpinned_preceding_occurrence_breaks_inheritance_without_scanning_earlier():
    before = _indexed(_SOURCE + " Alpha, 550 U.S. at 547. Id.")
    short, leaf = before.short_citations
    assert isinstance(leaf, IdCitation)
    stage = "reread_short_pin"
    before = before.replace_citation(short.record(stage).with_pin_cite_not_stated()).complete_substage(stage)
    result = _resolution(resolve_reporter_citation_pages(before).short_citations[-1])

    assert result.outcome is ReporterPageResolutionOutcome.NO_PIN
    assert result.pin_citation_id is result.pin_reading_index is None


def test_inherited_pin_pointer_refers_to_latest_historical_field_index():
    before = _indexed(_SOURCE + " Id.")
    root = before.roots[0]
    start = before.text.index("546")
    stage = "reread_root_pin"
    updated = root.record(stage).with_pin_cite(before.text, Span(start, start + 3))
    before = before.replace_citation(updated).complete_substage(stage)
    after = resolve_reporter_citation_pages(before)

    resolution = _resolution(after.short_citations[0])
    assert resolution.pin_citation_id == root.id
    assert resolution.pin_reading_index == 1
    assert resolution.pages[0].label == 546


def test_excessive_ranges_keep_source_and_an_explicit_unresolved_outcome():
    end = 546 + MAX_PINPOINT_LABELS
    before = _indexed(_SOURCE.replace("546", f"546-{end}"))
    after = resolve_reporter_citation_pages(before)
    resolution = _resolution(after.roots[0])

    assert resolution.outcome is ReporterPageResolutionOutcome.RANGE_TOO_LARGE
    assert resolution.pages == ()
    assert resolution.pin_citation_id == after.roots[0].id
    assert after.roots[0].get_pin_cite()[0].last == end


def test_resume_restores_exact_state_and_indexes_no_future_reading():
    before = _indexed(_SOURCE + " Id.")
    checkpoints = []
    ready = resolve_reporter_citation_pages(before, checkpoint=checkpoints.append)
    root = ready.roots[0]
    stage = "later_pin_check"
    start = ready.text.index("546")
    modified = ready.replace_citation(
        root.record(stage).with_pin_cite(ready.text, Span(start, start + 3))
    ).complete_substage(stage)
    after = Document.model_validate_json(modified.model_dump_json())

    assert checkpoints == [ready]
    assert after.get_substage(INDEX) == before
    assert after.get_substage(SUBSTAGE) == ready
    assert _resolution(after.roots[0]).pin_reading_index == 0
    with pytest.raises(ValueError, match="already completed"):
        resolve_reporter_citation_pages(after)
    with pytest.raises(ValueError, match="Index reporter-root opinion pages"):
        resolve_reporter_citation_pages(grow_roots(_document(_SOURCE)))


@pytest.mark.parametrize("corruption", ["root", "index", "locator", "pin", "page", "label", "confirmed"])
def test_loaded_history_rejects_forged_pinpoint_lineage(corruption):
    ready = resolve_reporter_citation_pages(_indexed(_SOURCE + " Id."))
    payload = ready.model_dump(mode="json")
    result = payload["citations"][-1]["reporter_page_resolutions"][0]
    if corruption == "root":
        result["root_id"] = "missing"
    elif corruption == "index":
        result["page_index_node_id"] = "missing"
    elif corruption == "locator":
        result["locator_citation_id"] = payload["citations"][-1]["id"]
    elif corruption == "pin":
        result["pin_reading_index"] = 99
    elif corruption == "page":
        result["pages"][0]["candidates"][0]["page_index"] = 99
    elif corruption == "label":
        result["pages"][0]["label"] = 999
    else:
        result["pages"][0]["candidates"][0]["opinion_id"] = "21"

    with pytest.raises(ValidationError):
        Document.model_validate(payload)


def _opinion_choice(candidate_index, *, page_index=0):
    return ReporterCitationOpinionDecision(
        choices=(ReporterOpinionPageChoice(page_index=page_index, candidate_index=candidate_index),),
        reason="Select the indicated writing where the context establishes it.",
    )


def test_model_selects_only_ambiguous_pages_and_replays_the_original_resolution():
    source = "Alpha v. Beta, 550 U.S. 544, 546-47 (2007). Id. Alpha at 549."
    indexed = _indexed(source, writings={"20": _pages("546", "547"), "21": _pages("546")})
    resolved = resolve_reporter_citation_pages(indexed)
    calls = []

    async def reviewer(context):
        calls.append(context)
        request = json.loads(context.request)
        assert request["written_pinpoint"] == "546-47"
        assert request["reporter_locator"] == "550 U.S. 544"
        (ambiguous,) = request["requested_pages"]
        assert ambiguous["page_index"] == 0
        assert ambiguous["label"] == 546
        assert [candidate["opinion_id"] for candidate in ambiguous["candidates"]] == ["20", "21"]
        for candidate in ambiguous["candidates"]:
            opinion = next(
                item
                for item in indexed.roots[0].reporter_root_opinion_page_index.opinions
                if item.opinion_id == candidate["opinion_id"]
            )
            offset = candidate["excerpt_offset"]
            assert opinion.text[offset : offset + len(candidate["excerpt"])] == candidate["excerpt"]
        return _opinion_choice(1 if len(calls) == 1 else None)

    callbacks = []
    reviewed = asyncio.run(
        select_reporter_citation_opinions(resolved, reviewer=reviewer, checkpoint=callbacks.append)
    )
    root, inherited, not_found = reviewed.citations
    assert [item.citation_id for item in calls] == [root.id, inherited.id]
    assert [item.opinion_id if item else None for item in root.get_reporter_page_selection()] == ["21", "20"]
    assert [item.opinion_id if item else None for item in inherited.get_reporter_page_selection()] == [
        None,
        "20",
    ]
    assert not_found.get_reporter_page_selection() == (None,)
    assert not not_found.reporter_opinion_reviews
    assert [_resolution(item) for item in reviewed.citations] == [
        _resolution(item) for item in resolved.citations
    ]

    restored = Document.model_validate_json(reviewed.model_dump_json())
    assert restored.get_substage(SUBSTAGE) == resolved
    assert restored.get_substage(SELECT_REPORTER_OPINIONS) == reviewed
    assert callbacks == [reviewed]
    assert asyncio.run(select_reporter_citation_opinions(restored, reviewer=reviewer)) == reviewed
    assert len(calls) == 2


def test_model_selection_does_not_confirm_unknown_reporter_pagination():
    bare = '<span class="star-pagination">*500</span>A page with unknown pagination.'
    resolved = resolve_reporter_citation_pages(_indexed(_SOURCE.replace("546", "500"), writings={"20": bare}))

    async def reviewer(context):
        (request,) = json.loads(context.request)["requested_pages"]
        assert request["candidates"][0]["pagination_confirmed"] is False
        return _opinion_choice(0)

    reviewed = asyncio.run(select_reporter_citation_opinions(resolved, reviewer=reviewer))
    (selected,) = reviewed.roots[0].get_reporter_page_selection()
    assert selected.pagination_confirmed is False
    assert selected == _resolution(resolved.roots[0]).pages[0].candidates[0]


def test_invented_candidates_stay_unresolved_and_fail_checkpoint_validation():
    resolved = resolve_reporter_citation_pages(
        _indexed(_SOURCE, writings={"20": _pages("546"), "21": _pages("546")})
    )

    async def wrong_candidate(_):
        return _opinion_choice(2)

    failed = asyncio.run(select_reporter_citation_opinions(resolved, reviewer=wrong_candidate))
    (review,) = failed.roots[0].reporter_opinion_reviews
    assert not review.decision
    assert "candidate_index" in review.failure_reason
    assert failed.roots[0].get_reporter_page_selection() == (None,)
    payload = failed.model_dump(mode="json")
    saved = payload["citations"][0]["reporter_opinion_reviews"][0]
    saved["decision"] = _opinion_choice(42).model_dump(mode="json")
    saved["failure_reason"] = None
    with pytest.raises(ValidationError, match="candidate_index"):
        Document.model_validate(payload)
    saved["decision"] = _opinion_choice(1).model_dump(mode="json")
    saved["resolution_index"] = 1
    with pytest.raises(ValidationError, match="latest earlier page resolution"):
        Document.model_validate(payload)


def test_mellea_repairs_a_candidate_index_and_reuses_the_saved_result(monkeypatch, tmp_path):
    resolved = resolve_reporter_citation_pages(
        _indexed(_SOURCE, writings={"20": _pages("546"), "21": _pages("546")})
    )
    decisions = [_opinion_choice(7), _opinion_choice(0)]
    calls = []

    async def instruct(_session, spec, *, strategy, model_options):
        calls.append(spec)
        assert strategy.loop_budget == 3
        assert model_options["max_tokens"] == 2000
        (requirement,) = spec.requirements
        outputs = [SimpleNamespace(value=decision.model_dump_json()) for decision in decisions]
        validations = [
            (
                requirement,
                requirement.validation_fn(SimpleNamespace(last_output=lambda output=output: output)),
            )
            for output in outputs
        ]
        return SimpleNamespace(
            result=outputs[-1],
            result_index=-1,
            sample_generations=outputs,
            sample_validations=[(validation,) for validation in validations],
            success=validations[-1][1].as_bool(),
        )

    monkeypatch.setattr(llm, "run_instruct_ivr", instruct)
    reviewer = MelleaReporterCitationOpinionReviewer(
        session=SimpleNamespace(backend=SimpleNamespace(model_id="fixture"))
    )
    with ReviewJournal(tmp_path, run_fingerprint="opinions"):
        reviewed = asyncio.run(select_reporter_citation_opinions(resolved, reviewer=reviewer))
    with ReviewJournal(tmp_path, run_fingerprint="opinions"):
        assert asyncio.run(select_reporter_citation_opinions(resolved, reviewer=reviewer)) == reviewed
    assert len(calls) == 1
    (saved,) = reviewed.roots[0].reporter_opinion_reviews
    assert saved.decision == decisions[-1]
    assert "candidate_index" in saved.attempts[0].failures[0]
    assert saved.attempts[1].failures == ()


def test_over_budget_and_changed_reading_have_no_model_calls():
    source = "Alpha v. Beta, 550 U.S. 544, 546-59 (2007)."
    pages = _pages(*(str(number) for number in range(546, 560)))
    resolved = resolve_reporter_citation_pages(_indexed(source, writings={"20": pages, "21": pages}))

    async def reviewer(_):
        pytest.fail("Opinion selection must not call the model")

    reviewed = asyncio.run(select_reporter_citation_opinions(resolved, reviewer=reviewer))
    assert reviewed.roots[0].reporter_opinion_reviews[0].failure_reason == (
        "Opinion selection exceeds its candidate budget"
    )
    assert reviewed.roots[0].get_reporter_page_selection() == (None,) * 14
    changed = resolved.replace_citation(
        resolved.roots[0].record("correct_pin").with_pin_cite_not_stated()
    ).complete_substage("correct_pin")
    with pytest.raises(ValueError, match="Rewind before page resolution"):
        asyncio.run(select_reporter_citation_opinions(changed, reviewer=reviewer))
