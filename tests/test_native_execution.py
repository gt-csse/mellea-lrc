"""Exercise native validation through the command-line boundary without providers."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from mellea_lrc import llm
from mellea_lrc.cli import main
from mellea_lrc.courtlistener import (
    CourtListenerCitationLookup,
    CourtListenerError,
    CourtListenerOpinion,
    CourtListenerOpinionCluster,
    CourtListenerOpinionClusterCitation,
)
from mellea_lrc.extraction.attribute_short_citations import SUBSTAGE as SHORT_ATTRIBUTION
from mellea_lrc.model.citations.reporter_content_review import (
    ReporterPinpointVerdict,
    ReporterSupportDecision,
)
from mellea_lrc.model.citations.short_review import REVIEW_SHORT_CITATIONS
from mellea_lrc.model.document import Document
from mellea_lrc.run_checkpoint import RunError, own_run

_FILING = "The legislature cannot impose that restriction."
_OPINION = "The legislature cannot impose that restriction under the constitution."
_SOURCE = f"{_FILING} Alpha v. Beta, 347 U.S. 483, 489 (1954). See Alpha at 489 for that holding. Id. at 489."
_KEEP = {"action": "keep", "quote": None}


class _CourtListener:
    def __init__(self, retry_seconds=None):
        self.retry_seconds = retry_seconds
        self.lookups = 0
        self.opinions = 0
        self.session = SimpleNamespace(close=lambda: None)

    def lookup_citation(self, volume, reporter, page):
        self.lookups += 1
        if self.retry_seconds is not None:
            raise CourtListenerError(
                "Rate limit",
                failure_type="api_limit",
                upstream_status_code=429,
                retryable=True,
                retry_after=self.retry_seconds,
            )
        assert (volume, reporter, page) == ("347", "U.S.", "483")
        cluster = CourtListenerOpinionCluster(
            cluster_id="1",
            case_name="Alpha v. Beta",
            date_filed="1954-05-17",
            court_id="scotus",
            citations=(CourtListenerOpinionClusterCitation("347", "U.S.", "483"),),
            sub_opinion_ids=("20",),
        )
        return CourtListenerCitationLookup("347 U.S. 483", 200, (cluster,))

    def get_opinion(self, identifier):
        self.opinions += 1
        assert identifier == "20"
        return CourtListenerOpinion(
            opinion_id="20",
            cluster_id="1",
            opinion_type="lead",
            html_with_citations=(
                f'<page-number label="489" volume="347" edition="U.S.">489</page-number><p>{_OPINION}</p>'
            ),
        )


def _offline(monkeypatch, client, *, interrupt=False):
    import importlib

    for name in ("retrieve_reporter_root_evidence", "retrieve_reporter_root_opinions"):
        module = importlib.import_module(f"mellea_lrc.workflows.{name}")
        monkeypatch.setattr(module, "CourtListenerClient", lambda: client)
    monkeypatch.setattr(llm, "start_mellea_session_from_env", lambda: SimpleNamespace(backend=None))
    calls = []

    async def instruct(_session, spec, *, strategy, model_options):
        schema = spec.output_format.__name__
        calls.append(schema)
        if schema == "ShortCitationDecision":
            if interrupt and calls.count(schema) == 2:
                raise OSError("Connection interrupted")
            decision = {
                "is_citation": True,
                "root_index": 0,
                "case_name": _KEEP,
                "pin_cite": _KEEP,
                "reason": "The short cite refers to Alpha.",
            }
        elif schema == "PropositionDecision":
            decision = {"quotes": [_FILING], "reason": "The filing states the cited rule."}
        else:
            assert spec.output_format is ReporterSupportDecision
            decision = {
                "result": "supported",
                "evidence": [{"opinion_id": "20", "quote": _OPINION}],
                "reason": "The cited passage states the same rule.",
            }
        output = SimpleNamespace(value=json.dumps(decision))
        checks = [
            (req, req.validation_fn(SimpleNamespace(last_output=lambda: output))) for req in spec.requirements
        ]
        assert all(result.as_bool() for _, result in checks), [
            (rule.description, result.reason) for rule, result in checks
        ]
        return SimpleNamespace(
            result=output,
            result_index=0,
            success=True,
            sample_generations=[output],
            sample_validations=[checks],
        )

    monkeypatch.setattr(llm, "run_instruct_ivr", instruct)
    return calls


def _record(output):
    directory = output.with_name(output.name + ".run")
    return directory, json.loads((directory / "run.json").read_bytes())


@pytest.mark.parametrize("include_content", (False, True), ids=("identity", "full_content"))
def test_cli_resumes_the_same_run_after_a_paid_review(tmp_path, monkeypatch, capsys, include_content):
    client = _CourtListener()
    calls = _offline(monkeypatch, client, interrupt=True)
    output = tmp_path / "native.json"
    source = tmp_path / "source.txt"
    source.write_text(_SOURCE, encoding="utf-8")
    options = [] if include_content else ["--identity-only"]
    args = [
        "validate",
        "--native",
        "--from-file",
        str(source),
        "--output",
        str(output),
        "--retrospective-date",
        "2025-04-18",
        *options,
    ]
    assert main(args) == 1
    assert "Resume" in capsys.readouterr().err
    assert not output.exists()
    directory, record = _record(output)
    assert record["status"] == "interrupted"
    assert record["options"]["retrospective_date"] == "2025-04-18"
    assert record["options"]["include_content"] is include_content
    saved = Document.model_validate_json((directory / "checkpoint.json").read_bytes())
    assert saved.substage_runs[-1] == SHORT_ATTRIBUTION
    assert len(list((directory / "reviews").glob("*.json"))) == 2  # Binding and one paid result.
    assert calls == ["ShortCitationDecision"] * 2
    assert main(["resume", str(output)]) == 0
    result = Document.model_validate_json(output.read_bytes())
    assert result.get_substage(SHORT_ATTRIBUTION) == saved
    assert len(result.short_citations) == 2
    assert all(item.short_reviews[0].decision for item in result.short_citations)
    assert calls.count("ShortCitationDecision") == 3
    assert client.lookups == 1
    if include_content:
        assert client.opinions == 1
        assert any(
            item.reporter_content_judgments[-1].verdict is ReporterPinpointVerdict.CORRECT_PINCITE
            and item.reporter_content_judgments[-1].page_assessment.correct_page
            for item in result.citations
        )
    else:
        assert result.substage_runs[-1] == REVIEW_SHORT_CITATIONS
        assert client.opinions == 0
    assert _record(output)[1]["status"] == "complete"
    counts = (len(calls), client.lookups, client.opinions)
    published = output.stat().st_mtime_ns
    assert main(["resume", str(output)]) == 0
    assert (len(calls), client.lookups, client.opinions) == counts
    assert output.stat().st_mtime_ns == published


def test_cli_respects_retry_after_and_protects_existing_output(tmp_path, monkeypatch, capsys):
    client = _CourtListener(retry_seconds=1800)
    _offline(monkeypatch, client)
    output = tmp_path / "native.json"
    assert main(["validate", "--native", "--identity-only", _SOURCE, "-o", str(output)]) == 1
    directory, record = _record(output)
    assert record["retry_not_before"] is not None
    assert main(["resume", str(output)]) == 1
    assert "cooldown" in capsys.readouterr().err
    assert client.lookups == 1

    record["retry_not_before"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    (directory / "run.json").write_text(json.dumps(record), encoding="utf-8")
    output.write_text("Existing output", encoding="utf-8")
    assert main(["resume", str(output)]) == 1
    assert output.read_text(encoding="utf-8") == "Existing output"
    assert client.lookups == 1
    output.unlink()
    client.retry_seconds = None
    assert main(["resume", str(output)]) == 0
    assert client.lookups == 2


def test_cli_stops_at_a_saved_docket_throttle_and_preserves_the_failed_checkpoint(tmp_path, monkeypatch):
    import importlib

    calls = []

    def search(query, search_type, cursor=None):
        calls.append((query, search_type, cursor))
        raise CourtListenerError(
            "Rate limit", failure_type="api_limit", upstream_status_code=429, retryable=True, retry_after=1800
        )

    step = importlib.import_module("mellea_lrc.workflows.retrieve_docket_root_evidence")
    client = SimpleNamespace(search=search, session=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(step, "CourtListenerClient", lambda: client)
    output = tmp_path / "native.json"
    assert (
        main(
            [
                "validate",
                "--native",
                "--identity-only",
                "Alpha v. Beta, No. 1:24-cv-01234 (D.D.C. 2024).",
                "-o",
                str(output),
            ]
        )
        == 1
    )
    assert len(calls) == 1
    directory, record = _record(output)
    assert record["retry_not_before"] is not None
    saved = Document.model_validate_json((directory / "checkpoint.json").read_bytes())
    assert step.SUBSTAGE not in saved.substage_runs
    (preserved,) = (directory / "failed-checkpoints").glob("*.json")
    failed = Document.model_validate_json(preserved.read_bytes())
    assert failed.substage_runs[-1] == step.SUBSTAGE
    assert failed.roots[0].docket_lookup.attempts[-1].failure.retry_after_seconds == 1800


def test_run_process_lock_rejects_another_owner(tmp_path):
    with own_run(tmp_path), pytest.raises(RunError, match="already active"), own_run(tmp_path):
        pytest.fail("Second owner acquired the locked run")
    with own_run(tmp_path):
        assert (tmp_path / "owner.lock").is_file()
