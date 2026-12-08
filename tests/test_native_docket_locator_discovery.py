"""Exercise optional model discovery and replay without external services."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mellea_lrc import llm
from mellea_lrc.extraction import find_docket_locators, find_full_reporter_locators
from mellea_lrc.extraction.docket_locator_candidates import MAX_DOCKET_CANDIDATES, docket_locator_candidates
from mellea_lrc.extraction.hunt_docket_locators import MelleaDocketLocatorReviewer, hunt_docket_locators
from mellea_lrc.llm.journal import ReviewJournal
from mellea_lrc.model import Document, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.docket_locator_review import DocketLocatorDecision
from mellea_lrc.model.execution import DOCKET_LOCATOR_REVIEW_SUBSTAGE, GROW_ROOTS_STAGES
from mellea_lrc.workflows.grow_roots import discover_root_locators_with_docket_review, grow_roots

_RULE_REPORTER, _RULE_DOCKET = GROW_ROOTS_STAGES[0].substages
_HUNT = DOCKET_LOCATOR_REVIEW_SUBSTAGE


def _document(text):
    return Document(
        text=text,
        source_metadata=SourceMetadata(path="test.txt"),
        preprocessing_metadata=PreprocessingMetadata(),
    )


def _rule_sites(document):
    return find_docket_locators(find_full_reporter_locators(document))


def _accepted(locator, number):
    return DocketLocatorDecision(
        is_docket_citation=True, locator=locator, docket_number=number, reason="Case docket"
    )


async def _accept(candidate):
    return _accepted(candidate.locator, candidate.docket_number)


def test_model_sites_remain_optional_and_replay_exactly_before_field_reading():
    initial = _document(
        "Doe v. Townes, No. 19 Civ. 8034 (S.D.N.Y. 2020); Smith v. Jones, "
        "Case No. 035547/2021 (N.Y. 2021); see 123 F.3d 456; ECF No. 113."
    )
    rule_only = grow_roots(initial)
    assert [item.locator[0].quote for item in rule_only.full_locators] == ["123 F.3d 456"]
    checkpoints = []
    discovered = asyncio.run(
        discover_root_locators_with_docket_review(initial, reviewer=_accept, checkpoint=checkpoints.append)
    )
    assert discovered.substage_runs == (_RULE_REPORTER, _RULE_DOCKET, _HUNT)
    assert [citation.locator[0].quote for citation in discovered.full_locators] == [
        "No. 19 Civ. 8034",
        "Case No. 035547/2021",
        "123 F.3d 456",
    ]
    assert all(not citation.case_name and not citation.root_id for citation in discovered.full_locators)
    assert [review.accepted for review in discovered.docket_locator_reviews] == [True, True]
    result = Document.model_validate_json(grow_roots(discovered).model_dump_json())
    for name, expected in zip(discovered.substage_runs, checkpoints[:-1], strict=True):
        assert result.get_substage(name) == expected
    assert result.get_stage(discovered.stage_runs[0]) == discovered
    assert result.full_locators[0].case_name[0].quote == "Doe v. Townes"

    payload = discovered.model_dump(mode="json")
    payload["citations"][-1]["nodes"][0]["substage"] = _HUNT
    with pytest.raises(ValidationError, match="only full docket citations"):
        Document.model_validate(payload)

    async def unexpected(_):
        pytest.fail("The completed discovery review must not be repeated")

    assert (
        asyncio.run(
            discover_root_locators_with_docket_review(result.get_substage(_HUNT), reviewer=unexpected)
        )
        == discovered
    )
    with pytest.raises(ValueError, match="already completed"):
        asyncio.run(discover_root_locators_with_docket_review(rule_only, reviewer=unexpected))


def test_acceptance_declining_and_forged_quotes_are_saved_separately():
    initial = _rule_sites(
        _document("Doe v. Townes, No. 19  Civ. 8034; Index No. 12345; Case No. 035547/2021.")
    )

    async def reviewer(candidate):
        if candidate.locator.startswith("No. 19"):
            return _accepted("No. 19 Civ. 8034", "19 Civ. 8034")
        if candidate.locator == "No. 12345":
            return DocketLocatorDecision(
                is_docket_citation=False, locator=None, docket_number=None, reason="Index reference"
            )
        return _accepted(candidate.locator, "035547/2022")

    hunted = asyncio.run(hunt_docket_locators(initial, reviewer=reviewer))
    accepted, declined, failed = hunted.docket_locator_reviews
    assert accepted.accepted
    assert declined.decision is not None and not declined.accepted
    assert failed.decision is None and "from the source" in failed.failure_reason
    (citation,) = hunted.full_locators
    assert citation.locator[0].quote == "No. 19  Civ. 8034"
    assert citation.locator[0].get_normalized().docket_number == "19  Civ. 8034"

    payload = hunted.model_dump(mode="json")
    payload["docket_locator_reviews"] = payload["docket_locator_reviews"][1:]
    with pytest.raises(ValidationError, match="needs an accepted site review"):
        Document.model_validate(payload)
    payload = hunted.model_dump(mode="json")
    payload["docket_locator_reviews"][0]["decision"]["docket_number"] = "19 Civ. 8035"
    with pytest.raises(ValidationError, match="from the source"):
        Document.model_validate(payload)


def test_candidates_mask_existing_sites_and_entries_and_have_fixed_bounds():
    source = (
        "See Case No. 1:24-cv-00123; ECF No. 42. See Alpha v. Beta, 23/09871, 123 F.3d 456. "
        "See Alpha v. Beta, 23: cv-384 (D. Tex. 2025). "
        "See Smith, 347 U.S. 483, 495-97, 22 F.3d 100. "
        + "x " * 100
        + "; ".join(f"See Case No. X-{number}" for number in range(90))
    )
    candidates = docket_locator_candidates(_rule_sites(_document(source)))
    assert len(candidates) == MAX_DOCKET_CANDIDATES
    assert [candidate.locator for candidate in candidates[:3]] == [
        "23/09871",
        "23: cv-384",
        "Case No. X-0",
    ]
    for candidate in candidates:
        assert source[candidate.locator_span.start : candidate.locator_span.end] == candidate.locator
        assert source[candidate.number_span.start : candidate.number_span.end] == candidate.docket_number
        assert len(candidate.context) <= len(candidate.locator) + 340


def test_interrupted_model_review_reuses_paid_result_and_repairs_grounding(monkeypatch, tmp_path):
    initial = _rule_sites(_document("No. 19 Civ. 8034; Case No. 035547/2021."))
    accepted_first = _accepted("No. 19 Civ. 8034", "19 Civ. 8034")
    invalid_first = _accepted("No. 19 Civ. 8034", "19 Civ. 8035")
    accepted_second = _accepted("Case No. 035547/2021", "035547/2021")
    replies = [
        [invalid_first.model_dump_json(), accepted_first.model_dump_json()],
        OSError("Transport interrupted"),
        [accepted_second.model_dump_json()],
    ]
    requests = []

    async def instruct(_session, spec, *, strategy, model_options):
        assert strategy.loop_budget == 3
        assert model_options["max_tokens"] == 800
        assert spec.output_format is DocketLocatorDecision
        (requirement,) = spec.requirements
        requests.append(spec.user_variables["locator"])
        response = replies.pop(0)
        if isinstance(response, OSError):
            raise response
        outputs = [SimpleNamespace(value=value) for value in response]
        checks = [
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
            sample_validations=[(check,) for check in checks],
            success=checks[-1][1].as_bool(),
        )

    monkeypatch.setattr(llm, "run_instruct_ivr", instruct)
    reviewer = MelleaDocketLocatorReviewer(session=SimpleNamespace(backend=SimpleNamespace(model_id="test")))
    with ReviewJournal(tmp_path, run_fingerprint="docket hunt"):
        with pytest.raises(OSError, match="Transport interrupted"):
            asyncio.run(hunt_docket_locators(initial, reviewer=reviewer))
    with ReviewJournal(tmp_path, run_fingerprint="docket hunt"):
        hunted = asyncio.run(hunt_docket_locators(initial, reviewer=reviewer))
    assert requests == ["No. 19 Civ. 8034", "Case No. 035547/2021", "Case No. 035547/2021"]
    first, second = hunted.docket_locator_reviews
    assert first.decision == accepted_first and second.decision == accepted_second
    assert "from the source" in first.attempts[0].failures[0]
    assert first.attempts[1].failures == ()


def test_model_discovery_requires_rule_checkpoint_and_handles_no_candidates():
    source = _document("See Case No. 1:24-cv-00123.")
    with pytest.raises(ValueError, match="both rule locator steps"):
        asyncio.run(hunt_docket_locators(source, reviewer=_accept))
    recorded = asyncio.run(hunt_docket_locators(_rule_sites(source)))
    assert recorded.docket_locator_reviews == ()
    assert recorded.substage_runs == (_RULE_REPORTER, _RULE_DOCKET, _HUNT)
