"""Check GovInfo fallback boundaries, saved evidence, and provider cooldowns."""

from __future__ import annotations

import importlib
from collections.abc import Callable

import pytest
from pydantic import ValidationError

from mellea_lrc.courtlistener import CourtListenerSearchResult
from mellea_lrc.govinfo import GovInfoError, GovInfoSearchPage
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata, Span
from mellea_lrc.model.citations import FullDocketCitation
from mellea_lrc.workflows import grow_roots, retrieve_docket_root_evidence, retrieve_govinfo_docket_evidence

lookup_module = importlib.import_module("mellea_lrc.workflows.retrieve_govinfo_docket_evidence")


class EmptyCourtListener:
    def search(self, query: str, search_type: str, cursor: str | None = None) -> CourtListenerSearchResult:
        return CourtListenerSearchResult(
            query=query, search_type=search_type, semantic=False, count=0, results=()
        )


class FakeGovInfo:
    def __init__(self, respond: Callable[[str, str], GovInfoSearchPage]) -> None:
        self.respond = respond
        self.calls: list[tuple[str, str]] = []

    def search(self, query: str, *, offset_mark: str = "*", page_size: int = 100) -> GovInfoSearchPage:
        self.calls.append((query, offset_mark))
        return self.respond(query, offset_mark)


def _document(text: str) -> Document:
    return Document.from_preprocessed(
        PreprocessedDocument(
            text=text,
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
        )
    )


def _searched(text: str) -> Document:
    return retrieve_docket_root_evidence(grow_roots(_document(text)), client=EmptyCourtListener())


def _page(*results: dict, count: int | None = None, mark: str | None = None) -> GovInfoSearchPage:
    total = len(results) if count is None else count
    raw = {"count": total, "results": list(results), "offsetMark": mark, "uninterpreted": {"keep": [1, 2]}}
    return GovInfoSearchPage(raw, results, total, mark)


def test_selects_fallback_roots_and_reuses_saved_evidence():
    before = _searched("Case No. 24-cv-123. Case No. 24-cv-124.")
    first, second = before.roots
    client = FakeGovInfo(
        lambda *_: _page(
            {"packageId": "USCOURTS-mad-24-cv-124", "unknown": {"nested": [1]}},
            {"package_id": "USCOURTS-mad-24-cv-124", "granuleId": "g1"},
            {"packageId": "invalid-id", "caseNumber": "other"},
        )
    )
    checkpoints = []

    saved = retrieve_govinfo_docket_evidence(
        before, root_ids=(second.id,), client=client, checkpoint=checkpoints.append
    )

    assert client.calls == [('collection:uscourts casenumber:("24-cv-124")', "*")]
    assert checkpoints == [saved]
    assert saved.roots[0] == first
    root = saved.roots[1]
    assert root.identity_judgments == second.identity_judgments
    evidence = root.govinfo_docket_lookup
    assert evidence.node_id == root.nodes[-1].id
    assert evidence.attempts[0].pages[0]["uninterpreted"] == {"keep": [1, 2]}
    assert evidence.attempts[0].pages[0]["results"][0]["unknown"] == {"nested": [1]}
    assert [candidate.result_index for candidate in evidence.candidates] == [0, 1, 2]
    assert evidence.shortlisted_candidate_indices == (0,)
    assert evidence.candidates[0].court_code == "mad"
    assert evidence.candidates[0].docket_number == "24-cv-124"
    assert evidence.candidates[1].granule_id == "g1"
    assert evidence.candidates[2].docket_number == "other"

    restored = Document.model_validate_json(saved.model_dump_json())
    assert restored == saved
    assert restored.get_substage(before.substage_runs[-1]) == before
    assert (
        retrieve_govinfo_docket_evidence(
            restored, root_ids=(second.id,), client=client, checkpoint=checkpoints.append
        )
        == restored
    )
    assert len(client.calls) == len(checkpoints) == 1

    with pytest.raises(ValueError, match="Rewind"):
        retrieve_govinfo_docket_evidence(restored, root_ids=(first.id,), client=client)

    tampered = restored.model_dump(mode="python")
    tampered["citations"][1]["govinfo_docket_lookup"]["candidates"][0]["court_code"] = "ca1"
    with pytest.raises(ValidationError, match="Candidate identifiers"):
        Document.model_validate(tampered)


def test_source_number_searches_compact_and_hyphenated_forms_without_rereading():
    source = "Acme v. Reed, No. 2210920 (Bankr. S.D.N.Y. 2024)."
    created = "grow_roots.discover_root_locators.find_docket_locators"
    grouped = "grow_roots.form_root_groups.form_roots"
    start = source.index("No. 2210920")
    end = start + len("No. 2210920")
    citation = FullDocketCitation.from_locator(
        citation_id="docket:compact",
        substage=created,
        source=source,
        span=Span(start, end),
        number_span=Span(end - 7, end),
    )
    formed = (
        _document(source)
        .add_citation(citation)
        .complete_substage(created)
        .replace_citation(citation.record(grouped).with_root(citation.id))
        .complete_substage(grouped)
    )
    before = retrieve_docket_root_evidence(formed, client=EmptyCourtListener())
    client = FakeGovInfo(
        lambda query, _: (
            _page({"packageId": "USCOURTS-nysb-1_22-bk-10920"}) if "22-10920" in query else _page()
        )
    )

    saved = retrieve_govinfo_docket_evidence(before, root_ids=(citation.id,), client=client)

    assert [query for query, _ in client.calls] == [
        'collection:uscourts casenumber:("2210920")',
        'collection:uscourts casenumber:("22-10920")',
    ]
    root = saved.roots[0]
    assert root.locator == citation.locator
    assert root.govinfo_docket_lookup.candidates[0].attempt_index == 1
    assert root.govinfo_docket_lookup.candidates[0].docket_number == "1:22-bk-10920"
    assert root.govinfo_docket_lookup.shortlisted_candidate_indices == (0,)


@pytest.mark.parametrize(("mark", "offsets"), [(None, ["*"]), ("next", ["*", "next"])])
def test_records_incomplete_pagination_and_preserves_received_results(mark, offsets):
    before = _searched("Case No. 24-cv-123.")
    client = FakeGovInfo(
        lambda _, offset: _page(
            {"packageId": f"USCOURTS-mad-24-cv-{123 if offset == '*' else 124}"}, count=8, mark=mark
        )
    )

    saved = retrieve_govinfo_docket_evidence(before, root_ids=(before.roots[0].id,), client=client)

    assert [offset for _, offset in client.calls] == offsets
    lookup = saved.roots[0].govinfo_docket_lookup
    assert lookup.attempts[0].failure.failure_type == "invalid_pagination"
    assert len(lookup.attempts[0].pages) == len(offsets)
    assert [(candidate.page_index, candidate.result_index) for candidate in lookup.candidates] == [
        (index, 0) for index in range(len(offsets))
    ]


def test_terminal_cooldown_defers_remaining_roots_and_preserves_first_page(monkeypatch):
    before = _searched("Case No. 24-cv-123. Case No. 24-cv-124.")
    monkeypatch.setattr(lookup_module.time, "sleep", lambda _: pytest.fail("Unexpected wait"))

    def respond(_: str, offset: str) -> GovInfoSearchPage:
        if offset == "*":
            return _page({"packageId": "USCOURTS-mad-24-cv-123"}, count=8, mark="next")
        raise GovInfoError(
            "Wait",
            failure_type="http_error",
            upstream_status_code=429,
            retry_after_seconds=240,
        )

    client = FakeGovInfo(respond)
    saved = retrieve_govinfo_docket_evidence(
        before, root_ids=tuple(root.id for root in before.roots), client=client
    )

    assert [offset for _, offset in client.calls] == ["*", "next"]
    first, second = (root.govinfo_docket_lookup for root in saved.roots)
    assert first.attempts[0].failure.retry_after_seconds == 240
    assert len(first.attempts[0].pages) == 1
    assert first.candidates[0].package_id == "USCOURTS-mad-24-cv-123"
    assert second.failure.failure_type == "deferred_by_cooldown"
    assert second.attempts == ()


def test_bounded_retry_keeps_failure_and_reuses_offset(monkeypatch):
    before = _searched("Case No. 24-cv-123.")
    delays = []
    monkeypatch.setattr(lookup_module.time, "sleep", delays.append)
    calls = 0

    def respond(_: str, offset: str) -> GovInfoSearchPage:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise GovInfoError("Timed out", failure_type="transport_error")
        assert offset == "*"
        return _page({"packageId": "USCOURTS-mad-24-cv-123"}, count=1, mark="next")

    saved = retrieve_govinfo_docket_evidence(
        before, root_ids=(before.roots[0].id,), client=FakeGovInfo(respond)
    )

    assert calls == 2
    assert delays == [1.0]
    attempt = saved.roots[0].govinfo_docket_lookup.attempts[0]
    assert attempt.failure is None
    assert attempt.retry_failures[0].failure_type == "transport_error"


def test_requires_prior_evidence_and_can_finish_an_empty_selection():
    before = grow_roots(_document("Case No. 24-cv-123."))
    with pytest.raises(ValueError, match="completed CourtListener"):
        retrieve_govinfo_docket_evidence(before, root_ids=())

    searched = retrieve_docket_root_evidence(before, client=EmptyCourtListener())
    with pytest.raises(ValueError, match="distinct docket root IDs"):
        retrieve_govinfo_docket_evidence(searched, root_ids=("unrecognized",))

    saved = retrieve_govinfo_docket_evidence(searched, root_ids=())
    assert saved.substage_runs[-1] == lookup_module.SUBSTAGE
    assert saved.roots == searched.roots
