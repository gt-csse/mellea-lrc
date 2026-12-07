"""Resume paid identity reviews from a run-owned journal."""

import asyncio
import json
import os
from dataclasses import replace
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from pydantic import BaseModel

from mellea_lrc import llm
from mellea_lrc.llm.identity_review import run_identity_review
from mellea_lrc.llm.journal import ReviewJournal, active_journal

_KEY = "unused-synthetic/provider+credential"
_ENDPOINT = "https://example.invalid/private-route"
_SPEC = llm.InstructIvrSpec(description="Review {{filing}}", user_variables={"filing": "Private prompt text"})


class _Decision(BaseModel):
    outcome: str


def _session(*, endpoint=_ENDPOINT, model="reviewer-model"):
    return SimpleNamespace(
        backend=SimpleNamespace(
            _api_key=_KEY, _base_url=endpoint, model_id=model, model_options={"temperature": 0}
        )
    )


def _validate(decision):
    if decision.outcome != "match":
        raise ValueError("The evidence requires a match")


def _interface(monkeypatch):
    responses = []
    calls = []

    async def fake_instruct(session, spec, *, strategy, model_options):
        calls.append((session, spec, strategy.loop_budget, model_options))
        response = responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        (requirement,) = spec.requirements
        outputs = [SimpleNamespace(value=value) for value in response]
        validations = tuple(
            (
                requirement,
                requirement.validation_fn(SimpleNamespace(last_output=lambda output=output: output)),
            )
            for output in outputs
        )
        return SimpleNamespace(
            result=outputs[-1],
            result_index=-1,
            sample_generations=outputs,
            sample_validations=[(validation,) for validation in validations],
            success=validations[-1][1].as_bool(),
        )

    monkeypatch.setattr(llm, "run_instruct_ivr", fake_instruct)
    return responses, calls


def _review(citation_id="cite-1", *, spec=_SPEC, session=None, validate=_validate, max_tokens=8000):
    return asyncio.run(
        run_identity_review(
            session or _session(),
            spec,
            _Decision,
            validate=validate,
            max_attempts=3,
            max_tokens=max_tokens,
            review_key=("review_reporter", citation_id),
        )
    )


def _entries(directory):
    return [path for path in directory.glob("*.json") if path.name != "run.json"]


def test_interrupted_reviews_replay_without_resending_completed_requests(tmp_path, monkeypatch):
    responses, calls = _interface(monkeypatch)
    responses.extend([["{", '{"outcome":"match"}'], OSError("provider disconnected")])
    with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
        first = _review()
        with pytest.raises(OSError, match="provider disconnected"):
            _review("cite-2")

    assert len(_entries(tmp_path)) == 1
    assert first[0] == _Decision(outcome="match")
    assert len(first[2]) == 2
    assert "JSON" in first[2][0].failures[0]

    responses.append(['{"outcome":"match"}'])
    with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
        assert _review() == first
        assert _review("cite-2")[0] == first[0]
    assert len(calls) == 3
    assert len(_entries(tmp_path)) == 2


def test_exhausted_repair_is_replayed_and_changed_inputs_fail_closed(tmp_path, monkeypatch):
    responses, calls = _interface(monkeypatch)
    responses.append(['{"outcome":"unavailable"}'])
    with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
        first = _review()
    assert first[0] is None
    assert first[1] == "The evidence requires a match"
    assert first[2][0].failures == (first[1],)

    with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
        assert _review() == first
        changes = (
            {"spec": replace(_SPEC, user_variables={"filing": "changed"})},
            {"session": _session(model="another-model")},
            {"session": _session(endpoint="https://other.example.invalid")},
            {"max_tokens": 2000},
        )
        for change in changes:
            with pytest.raises(ValueError, match="review inputs changed"):
                _review(**change)
    with pytest.raises(ValueError, match="different run"):
        with ReviewJournal(tmp_path, run_fingerprint="different document"):
            pytest.fail("A changed run must not reopen the journal")
    assert len(calls) == 1


def test_replay_checks_model_decision_with_current_evidence(tmp_path, monkeypatch):
    responses, calls = _interface(monkeypatch)
    responses.append(['{"outcome":"match"}'])
    with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
        _review()

    def changed_validation(decision):
        raise ValueError("The filing no longer supports this answer")

    with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
        with pytest.raises(ValueError, match="filing no longer supports"):
            _review(validate=changed_validation)
    assert len(calls) == 1


def test_credentials_and_prompts_stay_out_of_journal(tmp_path, monkeypatch):
    responses, calls = _interface(monkeypatch)
    responses.extend([['{"outcome":"match"}'], [_KEY], [quote(_KEY, safe="")]])
    with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
        _review()
        for citation_id in ("cite-2", "cite-3"):
            with pytest.raises(ValueError, match="contains provider credentials"):
                _review(citation_id)
    assert len(calls) == 3
    assert len(_entries(tmp_path)) == 1
    for path in tmp_path.iterdir():
        saved = path.read_text(encoding="utf-8")
        assert _KEY not in saved
        assert _ENDPOINT not in saved
        assert "Private prompt text" not in saved


def test_changed_record_aborts_without_provider_call(tmp_path, monkeypatch):
    responses, calls = _interface(monkeypatch)
    responses.append(['{"outcome":"match"}'])
    with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
        _review()
    (entry_file,) = _entries(tmp_path)
    entry = json.loads(entry_file.read_text(encoding="utf-8"))
    entry["result"]["decision"]["outcome"] = "changed"
    entry_file.write_text(json.dumps(entry), encoding="utf-8")

    with pytest.raises(ValueError, match="review result changed"):
        with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
            _review()
    assert active_journal() is None
    assert len(calls) == 1


def test_failed_publish_leaves_complete_entry_and_cleans_temporary_file(tmp_path, monkeypatch):
    responses, calls = _interface(monkeypatch)
    responses.extend([['{"outcome":"match"}'], ['{"outcome":"match"}'], ['{"outcome":"match"}']])

    def fail_publish(source, destination):
        raise OSError("journal storage unavailable")

    with ReviewJournal(tmp_path, run_fingerprint="document and settings"):
        first = _review()
        with monkeypatch.context() as patch:
            patch.setattr(os, "link", fail_publish)
            with pytest.raises(OSError, match="storage unavailable"):
                _review("cite-2")
        assert _review() == first
        assert len(_entries(tmp_path)) == 1
        assert not list(tmp_path.glob("*.tmp"))
        assert _review("cite-2") == first
    assert len(calls) == 3
