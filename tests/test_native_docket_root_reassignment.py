"""Docket partitions update complete attachments and preserve the rule checkpoint."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.docket_root_review import SUBSTAGE, DocketRootPartition
from mellea_lrc.model.citations.history import latest
from mellea_lrc.workflows import grow_roots
from mellea_lrc.workflows.reassign_docket_roots import MelleaDocketRootReviewer, reassign_docket_roots

_SOURCE = (
    "Alpha v. Reed, Case No. 1:24-cv-123 (D. Mass. 2024). "
    "Alpha v. Reed, Case No. 2:24-cv-123 (D. Mass. 2024). "
    "See also Case No. 2:24-cv-123 (D. Mass. 2024)."
)


def _document(text=_SOURCE):
    return Document.from_preprocessed(
        PreprocessedDocument(
            text=text,
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
        )
    )


def test_reassignment_moves_all_attachments_and_replays_previous_roots():
    source = grow_roots(_document())
    first, second = source.roots
    assert [latest(citation.root_id) for citation in source.full_locators] == [first.id, second.id, second.id]
    calls = []
    checkpoints = []

    async def review(context):
        calls.append(context)
        assert [item["docket_number"] for item in context.filing_candidates()] == [
            "1:24-cv-123",
            "2:24-cv-123",
        ]
        return DocketRootPartition(groups=((1, 0),), reason="Parallel spellings of the same cited docket")

    result = asyncio.run(reassign_docket_roots(source, reviewer=review, checkpoint=checkpoints.append))
    assert [latest(citation.root_id) for citation in result.full_locators] == [first.id] * 3
    assert result.roots[0].docket_root_review.candidate_ids == (first.id, second.id)
    assert checkpoints == [result]
    restored = Document.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.get_stage("grow_roots.form_root_groups") == source
    assert restored.get_substage(SUBSTAGE) == result
    assert asyncio.run(reassign_docket_roots(restored, reviewer=review)) == result
    assert len(calls) == 1
    payload = result.model_dump(mode="json")
    payload["citations"][0]["docket_root_review"]["candidate_ids"][1] = "invented-root"
    with pytest.raises(ValueError, match="prior docket roots"):
        Document.model_validate(payload)


def test_incomplete_partition_is_saved_as_failed_and_keeps_rule_roots():
    source = grow_roots(_document())

    async def review(_context):
        return DocketRootPartition(groups=((0,),), reason="Missing the second candidate")

    result = asyncio.run(reassign_docket_roots(source, reviewer=review))
    assert [root.id for root in result.roots] == [root.id for root in source.roots]
    review_record = result.roots[0].docket_root_review
    assert review_record.decision is None
    assert "all candidate indices" in review_record.failure_reason


@pytest.mark.parametrize("index", [False, "0"])
def test_partition_does_not_coerce_candidate_indices(index):
    with pytest.raises(ValueError, match="valid integer"):
        DocketRootPartition.model_validate({"groups": [[index, 1]], "reason": "Same case"})


def test_no_similar_dockets_commits_empty_checkpoint_without_model():
    source = grow_roots(_document("Alpha v. Reed, Case No. 1:24-cv-123 (D. Mass. 2024)."))
    result = asyncio.run(reassign_docket_roots(source))
    assert result.roots == source.roots
    assert result.substage_runs[-1] == SUBSTAGE
    with pytest.raises(ValueError, match="must follow root formation"):
        _document().complete_substage(SUBSTAGE)


def test_mellea_repair_checks_candidate_coverage_and_reuses_review_on_resume(monkeypatch, tmp_path):
    from mellea_lrc import llm
    from mellea_lrc.llm.journal import ReviewJournal

    incomplete = DocketRootPartition(groups=((0,),), reason="Incomplete")
    complete = DocketRootPartition(groups=((0, 1),), reason="The same cited case")
    outputs = [SimpleNamespace(value=decision.model_dump_json()) for decision in (incomplete, complete)]
    calls = []

    async def fake_instruct(session, spec, *, strategy, model_options):
        calls.append(spec)
        assert spec.output_format is DocketRootPartition
        assert strategy.loop_budget == 3
        assert [item["index"] for item in json.loads(spec.user_variables["candidates"])] == [0, 1]
        (requirement,) = spec.requirements
        validations = [
            requirement.validation_fn(SimpleNamespace(last_output=lambda output=output: output))
            for output in outputs
        ]
        assert [validation.as_bool() for validation in validations] == [False, True]
        return SimpleNamespace(
            success=True,
            result=outputs[-1],
            result_index=1,
            sample_generations=outputs,
            sample_validations=[[(requirement, validation)] for validation in validations],
        )

    monkeypatch.setattr(llm, "run_instruct_ivr", fake_instruct)
    source = grow_roots(_document())
    with ReviewJournal(tmp_path, run_fingerprint="docket grouping fixture"):
        result = asyncio.run(
            reassign_docket_roots(source, reviewer=MelleaDocketRootReviewer(session=object()))
        )
    with ReviewJournal(tmp_path, run_fingerprint="docket grouping fixture"):
        assert (
            asyncio.run(reassign_docket_roots(source, reviewer=MelleaDocketRootReviewer(session=object())))
            == result
        )
    assert len(calls) == 1
    review = result.roots[0].docket_root_review
    assert review.decision == complete
    assert "all candidate indices" in review.attempts[0].failures[0]
