"""Review short citations with bounded source readings and journaled attempts."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mellea_lrc import llm
from mellea_lrc.extraction import attribute_short_citations, discover_short_citations
from mellea_lrc.extraction.attribute_short_citations import SUBSTAGE as RULE_ATTRIBUTION
from mellea_lrc.llm.journal import ReviewJournal
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata, Span
from mellea_lrc.model.citations import IdCitation, latest
from mellea_lrc.model.citations.reporter_page_resolution import RESOLVE_REPORTER_PAGES
from mellea_lrc.model.citations.short_review import ShortCitationDecision, ShortCitationReviewResult
from mellea_lrc.workflows import grow_roots
from mellea_lrc.workflows.review_short_citations import SUBSTAGE, review_short_citations
from mellea_lrc.workflows.short_citation_review_mellea import MelleaShortCitationReviewer

_ALPHA = "Alpha v. Beta, 347 U.S. 483, 484 (1954). "
_SECOND = "Alpha v. Gamma, 348 U.S. 500 (1955). "


def _read(text: str) -> Document:
    source = PreprocessedDocument(
        text=text,
        source_metadata=SourceMetadata(path="filing.txt"),
        preprocessing_metadata=PreprocessingMetadata(),
    )
    return attribute_short_citations(discover_short_citations(grow_roots(Document.from_preprocessed(source))))


def _decision(root_index=0, *, is_citation=True, name=None, pin=None):
    return ShortCitationDecision.model_validate(
        {
            "is_citation": is_citation,
            "root_index": root_index,
            "case_name": {"action": "keep" if name is None else "replace", "quote": name},
            "pin_cite": {"action": "keep" if pin is None else "replace", "quote": pin},
            "reason": "Read the case and its immediate context.",
        }
    )


def test_reviewed_attachment_feeds_id_and_a_failed_review_keeps_that_deterministic_link():
    before = _read(_ALPHA + _SECOND + "See Alpha at 505. Id.")
    expected = before.roots[1].id
    checkpoints = []

    async def review(context):
        if isinstance(context.citation, IdCitation):
            assert context.candidate_root_ids == (expected,)
            return ShortCitationReviewResult(failure_reason="No admissible answer")
        assert context.candidate_root_ids == tuple(root.id for root in before.roots)
        return _decision(1)

    result = asyncio.run(review_short_citations(before, reviewer=review, checkpoint=checkpoints.append))
    reference, id_leaf = result.short_citations
    assert not before.short_citations[0].root_id[-1].value
    assert latest(reference.root_id) == latest(id_leaf.root_id) == expected
    assert id_leaf.short_reviews[0].failure_reason == "No admissible answer"
    assert checkpoints == [result]
    assert result.full_locators == before.full_locators
    assert Document.model_validate_json(result.model_dump_json()) == result
    assert result.get_substage(RULE_ATTRIBUTION) == before
    assert asyncio.run(review_short_citations(result, reviewer=review)) == result


def test_reread_uses_original_whitespace_and_entire_written_pinpoint():
    source = _ALPHA + "See Alpha  Corp., 347 U.S. at 489–90."
    before = _read(source)
    old_pin = source.index("484")
    prior = before.short_citations[0].record("old_reader").with_pin_cite(source, Span(old_pin, old_pin + 3))
    before = before.replace_citation(prior).complete_substage("old_reader")

    async def review(context):
        assert len(context.candidates) == 1
        return _decision(name="Alpha Corp.", pin="489–90")

    result = asyncio.run(review_short_citations(before, reviewer=review))
    (leaf,) = result.short_citations
    assert leaf.locator == prior.locator
    assert leaf.case_name[-1].quote == "Alpha  Corp."
    assert leaf.pin_cite[:-1] == prior.pin_cite
    assert leaf.pin_cite[-1].quote == "489–90"
    assert leaf.pin_cite[-1].node_id == leaf.case_name[-1].node_id == leaf.short_reviews[0].node_id
    assert result.get_substage("old_reader") == before

    payload = result.model_dump(mode="python")
    payload["citations"][-1]["short_reviews"][0]["decision"]["pin_cite"]["quote"] = "489"
    with pytest.raises(ValidationError, match="ground in its saved filing window"):
        Document.model_validate(payload)


@pytest.mark.parametrize(
    "decision",
    [_decision(2), _decision(name="Alpha v. Beta"), _decision(pin="484"), _decision(pin="489")],
)
def test_invalid_model_choices_keep_existing_rule_and_fields(decision):
    before = _read(_ALPHA + "See Alpha, 347 U.S. at 489–90.")

    async def review(_context):
        return decision

    result = asyncio.run(review_short_citations(before, reviewer=review))
    previous, current = before.short_citations[0], result.short_citations[0]
    assert current.short_reviews[0].failure_reason
    assert current.short_reviews[0].decision is None
    assert current.root_id == previous.root_id
    assert current.case_name == previous.case_name
    assert current.pin_cite == previous.pin_cite


def test_rejected_reference_removes_attachment_without_erasing_source():
    before = _read(_ALPHA + "Alpha at 489. Id.")

    async def review(context):
        if isinstance(context.citation, IdCitation):
            assert context.candidate_root_ids == ()
            return _decision(None)
        return _decision(None, is_citation=False)

    result = asyncio.run(review_short_citations(before, reviewer=review))
    named, id_leaf = result.short_citations
    assert not named.short_reviews[0].decision.is_citation
    assert latest(named.root_id) is None
    assert latest(id_leaf.root_id) is None
    assert named.case_name == before.short_citations[0].case_name
    assert named.pin_cite == before.short_citations[0].pin_cite


def test_id_cannot_attach_forward_or_cross_noncase_site():
    before = _read("See Alpha at 486. Id. " + _ALPHA + "42 U.S.C. § 1983. Id.")

    async def review(context):
        if isinstance(context.citation, IdCitation):
            assert context.candidate_root_ids == ()
            return _decision(None)
        return _decision()

    result = asyncio.run(review_short_citations(before, reviewer=review))
    assert all(
        latest(item.root_id) is None for item in result.short_citations if isinstance(item, IdCitation)
    )


def test_review_requires_rule_checkpoint_and_precedes_pinpoint_resolution():
    before = _read(_ALPHA + "Id.")
    with pytest.raises(ValueError, match="deterministic short citation attribution"):
        asyncio.run(review_short_citations(before.get_substage("discover_short_citations")))
    with pytest.raises(ValueError, match="Rewind to before reporter page resolution"):
        asyncio.run(review_short_citations(before.complete_substage(RESOLVE_REPORTER_PAGES)))
    assert SUBSTAGE in asyncio.run(review_short_citations(_read("No citations."))).substage_runs


def test_mellea_validates_and_replays_completed_review(tmp_path, monkeypatch):
    before = _read(_ALPHA + "See Alpha at 489–90.")
    calls = []
    responses = [_decision(pin="489").model_dump_json(), _decision().model_dump_json()]

    async def instruct(session, spec, *, strategy, model_options):
        calls.append((strategy.loop_budget, model_options, spec.output_format))
        (requirement,) = spec.requirements
        outputs = [SimpleNamespace(value=response) for response in responses]
        validations = [
            [(requirement, requirement.validation_fn(SimpleNamespace(last_output=lambda: output)))]
            for output in outputs
        ]
        return SimpleNamespace(
            result=outputs[-1],
            result_index=-1,
            success=validations[-1][0][1].as_bool(),
            sample_generations=outputs,
            sample_validations=validations,
        )

    monkeypatch.setattr(llm, "run_instruct_ivr", instruct)
    reviewer = MelleaShortCitationReviewer(session=SimpleNamespace(backend=None))
    for _ in range(2):
        with ReviewJournal(tmp_path, run_fingerprint="short cite source and settings"):
            result = asyncio.run(review_short_citations(before, reviewer=reviewer))
        attempts = result.short_citations[0].short_reviews[0].attempts
        assert attempts[0].failures == ("Copy the complete written pin_cite from its allowed filing window",)
        assert not attempts[1].failures
    assert calls == [(3, {"temperature": 0, "max_tokens": 8000}, ShortCitationDecision)]
