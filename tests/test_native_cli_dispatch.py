"""Check CLI routing and output contracts without contacting providers."""

import json
from datetime import date
from pathlib import Path

import pytest

from mellea_lrc import cli
from mellea_lrc.serialization import deserialize_validated_document
from mellea_lrc.validation import initialize_validation


@pytest.fixture
def legacy_calls(monkeypatch):
    calls = []

    async def validate(document):
        calls.append(document)
        return initialize_validation(document)

    monkeypatch.setattr(cli, "validate_document", validate)
    return calls


@pytest.mark.parametrize("flags", [[], ["--from-text"]])
def test_legacy_literal_stays_text_when_it_names_a_real_file(tmp_path, capsys, legacy_calls, flags):
    source = tmp_path / "filing.txt"
    source.write_text("See 347 U.S. 483.", encoding="utf-8")

    assert cli.main(["validate", str(source), *flags]) == 0

    captured = capsys.readouterr()
    artifact = json.loads(captured.out)
    assert artifact["artifact_type"] == "validated_document"
    assert deserialize_validated_document(artifact).source.text == str(source)
    assert "Parsed " in captured.err
    assert len(legacy_calls) == 1
    assert set(tmp_path.iterdir()) == {source}


def test_legacy_file_output_remains_validated_document_json(tmp_path, capsys, legacy_calls):
    source = tmp_path / "filing.txt"
    text = "See Brown v. Board of Education, 347 U.S. 483, 495 (1954)."
    source.write_text(text, encoding="utf-8")
    output = tmp_path / "validated.json"
    output.write_text("Previous export", encoding="utf-8")

    assert cli.main(["validate", "--from-file", str(source), "-o", str(output)]) == 0

    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(output) in captured.err
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["artifact_type"] == "validated_document"
    document = deserialize_validated_document(artifact)
    assert document.source.text == text
    assert len(document.citations) == 1
    assert len(legacy_calls) == 1
    assert set(tmp_path.iterdir()) == {source, output}


def _saved_native_document(output, text):
    from mellea_lrc.model import Document, PreprocessingMetadata, SourceMetadata

    document = Document(
        text=text,
        source_metadata=SourceMetadata(),
        preprocessing_metadata=PreprocessingMetadata(),
    )
    output.write_text(document.model_dump_json(), encoding="utf-8")
    return document


def test_native_file_passes_only_explicit_run_options(tmp_path, monkeypatch, capsys, legacy_calls):
    from mellea_lrc import execution
    from mellea_lrc.model import Document

    source = tmp_path / "filing.txt"
    source.write_text("Prepared source", encoding="utf-8")
    output = tmp_path / "native.json"
    config = tmp_path / "ml-cite.json"
    model = {
        "model_id": "fixture/model",
        "revision": "a" * 40,
        "variant": "augmented",
        "device": "cpu",
        "context_before": 20,
        "context_after": 30,
        "batch_size": 1,
    }
    config.write_text(json.dumps(model), encoding="utf-8")
    calls = []

    async def validate(actual_source, actual_output, *, options):
        calls.append((actual_source, actual_output, options))
        return _saved_native_document(actual_output, actual_source.read_text(encoding="utf-8"))

    monkeypatch.setattr(execution, "validate", validate)
    assert (
        cli.main(
            [
                "validate",
                str(source),
                "--native",
                "--from-file",
                "--identity-only",
                "--retrospective-date",
                "2025-04-18",
                "--ml-cite-config",
                str(config),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    ((actual_source, actual_output, options),) = calls
    assert actual_source == source
    assert isinstance(actual_source, Path)
    assert actual_output == output
    assert options.include_content is False
    assert options.retrospective_date == date(2025, 4, 18)
    assert options.ml_cite.model_dump(mode="json") == model
    assert Document.model_validate_json(output.read_bytes()).text == "Prepared source"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(output) in captured.err
    assert legacy_calls == []


def test_native_default_is_literal_and_includes_content(tmp_path, monkeypatch, legacy_calls):
    from mellea_lrc import execution

    source = tmp_path / "filing.txt"
    source.write_text("File contents", encoding="utf-8")
    output = tmp_path / "native.json"
    calls = []

    async def validate(actual_source, actual_output, *, options):
        calls.append((actual_source, options))
        return _saved_native_document(actual_output, actual_source)

    monkeypatch.setattr(execution, "validate", validate)
    assert cli.main(["validate", str(source), "--native", "-o", str(output)]) == 0

    ((actual_source, options),) = calls
    assert actual_source == str(source)
    assert isinstance(actual_source, str)
    assert options.include_content is True
    assert options.retrospective_date is None
    assert options.ml_cite is None
    assert legacy_calls == []


@pytest.mark.parametrize(
    "args",
    [
        ["validate", "literal", "--native"],
        ["validate", "literal", "--identity-only"],
        ["validate", "literal", "--retrospective-date", "2025-04-18"],
        ["validate", "literal", "--ml-cite-config", "unused.json"],
        ["validate", "literal", "--native", "-o", "unused.json", "--retrospective-date", "not-a-date"],
        ["resume"],
    ],
)
def test_cli_rejects_incomplete_or_incompatible_native_arguments(args, capsys, legacy_calls):
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert capsys.readouterr().err
    assert legacy_calls == []


def test_native_rejects_invalid_ml_config_before_execution(tmp_path, capsys, legacy_calls):
    output = tmp_path / "native.json"
    invalid_config = tmp_path / "invalid.json"
    invalid_config.write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        cli.main(
            ["validate", "literal", "--native", "-o", str(output), "--ml-cite-config", str(invalid_config)]
        )

    assert error.value.code == 2
    assert "--ml-cite-config" in capsys.readouterr().err
    assert not output.exists()
    assert legacy_calls == []


def test_resume_dispatches_unpublished_output_path_and_prints_safe_errors(
    tmp_path, monkeypatch, capsys, legacy_calls
):
    from mellea_lrc import execution
    from mellea_lrc.run_checkpoint import RunError

    output = tmp_path / "native.json"
    calls = []

    async def resume(path):
        calls.append(path)
        if len(calls) == 2:
            raise RunError("Resume requires matching run metadata")
        assert not path.exists()
        return _saved_native_document(path, "Saved filing")

    monkeypatch.setattr(execution, "resume", resume)
    assert cli.main(["resume", str(output)]) == 0
    first = capsys.readouterr()
    assert first.out == ""
    before = output.read_bytes()

    assert cli.main(["resume", str(output)]) == 1
    second = capsys.readouterr()
    assert second.out == ""
    assert "matching run metadata" in second.err
    assert "Traceback" not in second.err
    assert calls == [output, output]
    assert output.read_bytes() == before
    assert legacy_calls == []
