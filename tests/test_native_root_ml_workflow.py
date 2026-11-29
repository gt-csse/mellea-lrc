"""Check the opt-in root field reader in the synchronous native workflow."""

import pytest

from mellea_lrc.config.extraction import ExtractionRules
from mellea_lrc.extraction.field_readers.ml_cite import MLReaderConfig
from mellea_lrc.extraction.resolve_colocations import SUBSTAGE as COLOCATIONS
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata, Span
from mellea_lrc.model.citations.ml_field_reading import MLFieldPrediction
from mellea_lrc.model.execution import ML_ROOT_FIELDS_BEFORE, ML_ROOT_FIELDS_SUBSTAGE
from mellea_lrc.workflows import grow_roots
from mellea_lrc.workflows.grow_roots import discover_root_locators, read_root_fields

CONFIG = MLReaderConfig(
    model_id="fixture/model",
    revision="a" * 40,
    variant="bert",
    device="cpu",
    context_before=384,
    context_after=128,
    batch_size=8,
)
SOURCE = (
    "Alpha v. Beta, 123 F.3d 456, 459 (2d Cir. 2000). Illformed text. "
    "Smith v. Jones, No. 1:24-cv-00123, ECF No. 113 (D. Ariz. 2024)."
)


def _document(text=SOURCE):
    return Document.from_preprocessed(
        PreprocessedDocument(
            text=text,
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
        )
    )


def _span(quote):
    origin = SOURCE.index(quote)
    return Span(origin, origin + len(quote))


def _prediction(**fields):
    return MLFieldPrediction(
        model_id=CONFIG.model_id,
        revision=CONFIG.revision,
        variant=CONFIG.variant,
        context_span=Span(0, len(SOURCE)),
        **fields,
    )


class _Reader:
    def __init__(self, predictions):
        self.predictions = predictions
        self.calls = []

    def predict_many(self, source, locators):
        self.calls.append((source, locators))
        return self.predictions


def _install_reader(monkeypatch, predictions):
    reader = _Reader(predictions)

    def load(config):
        assert config == CONFIG
        return reader

    monkeypatch.setattr("mellea_lrc.extraction.predict_root_fields_ml.get_ml_reader", load)
    return reader


def _no_inference(monkeypatch):
    def load(_config):
        pytest.fail("Should use the saved predictions or deterministic rules")

    monkeypatch.setattr("mellea_lrc.extraction.predict_root_fields_ml.get_ml_reader", load)


def test_ml_reads_full_reporter_and_docket_in_one_batch_and_replays_without_model(monkeypatch):
    reporter_prediction = _prediction(
        case_name=_span("Beta"),
        court=_span("2d Cir."),
        date=_span("2000"),
        pin_cite=_span("456"),
    )
    docket_prediction = _prediction(
        case_name=_span("Jones"),
        court=_span("D. Ariz."),
        date=_span("2024"),
    )
    reader = _install_reader(monkeypatch, (reporter_prediction, docket_prediction))
    checkpoints = []
    initial = _document()

    result = grow_roots(initial, ml_cite=CONFIG, checkpoint=checkpoints.append)
    reporter, docket = result.full_locators
    assert reader.calls == [(SOURCE, (reporter.locator_span, docket.locator_span))]
    assert reporter.case_name[-1].quote == "Beta"
    assert (reporter.court[-1].quote, reporter.date[-1].quote) == ("2d Cir.", "2000")
    assert reporter.pin_cite[-1].quote == "459"
    assert docket.case_name[-1].quote == "Jones"
    assert (docket.court[-1].quote, docket.date[-1].quote) == ("D. Ariz.", "2024")
    assert docket.docket_entry[-1].quote == "ECF No. 113"

    restored = Document.model_validate_json(result.model_dump_json())
    saved = restored.get_substage(ML_ROOT_FIELDS_SUBSTAGE)
    assert saved == next(item for item in checkpoints if item.runs[-1].name == ML_ROOT_FIELDS_SUBSTAGE)
    assert all(not citation.case_name for citation in saved.full_locators)
    assert tuple(item.get_ml_field_prediction() for item in saved.full_locators) == reader.predictions

    _no_inference(monkeypatch)
    prediction_index = next(
        index for index, run in enumerate(result.runs) if run.name == ML_ROOT_FIELDS_SUBSTAGE
    )
    for index, run in enumerate(result.runs[prediction_index:], prediction_index):
        replay = restored.get_stage if run.kind == "stage" else restored.get_substage
        resumed_checkpoints = []
        assert grow_roots(replay(run.name), checkpoint=resumed_checkpoints.append) == result
        assert resumed_checkpoints == checkpoints[index + 1 :]
    with pytest.raises(ValueError, match="Rewind before ML-cite prediction"):
        grow_roots(saved, ml_cite=CONFIG.model_copy(update={"revision": "b" * 40}))


def test_unusable_or_missing_ml_fields_fall_back_to_rules(monkeypatch):
    bad_prediction = _prediction(
        case_name=None,
        court=_span("Illformed"),
        date=_span("2024"),  # This year belongs to the next citation.
    )
    reader = _install_reader(monkeypatch, (bad_prediction, _prediction()))
    initial = _document()
    discovered = discover_root_locators(initial)

    result = read_root_fields(discovered, ml_cite=CONFIG)
    rules_only = read_root_fields(discovered)
    assert len(reader.calls) == 1
    assert result.full_locators[0].get_ml_field_prediction() == bad_prediction
    for hybrid, rules in zip(result.full_locators, rules_only.full_locators, strict=True):
        for field in ("case_name", "court", "date", "pin_cite"):
            hybrid_readings, rule_readings = (getattr(item, field) or () for item in (hybrid, rules))
            assert [item.quote for item in hybrid_readings] == [item.quote for item in rule_readings]


def test_rule_checkpoints_stay_compatible_and_cannot_switch_after_resolution(monkeypatch):
    _no_inference(monkeypatch)
    original = grow_roots(_document())
    saved = Document.model_validate_json(original.model_dump_json())
    rules_checkpoint = saved.get_substage(ML_ROOT_FIELDS_BEFORE)
    assert grow_roots(rules_checkpoint) == original

    with pytest.raises(ValueError, match="Rewind before case-name resolution"):
        grow_roots(rules_checkpoint, ml_cite=CONFIG)
    with pytest.raises(ValueError, match="workflow order"):
        discover_root_locators(_document()).complete_substage(ML_ROOT_FIELDS_SUBSTAGE)


def test_partial_ml_batch_is_rejected_before_recording_predictions(monkeypatch):
    _install_reader(monkeypatch, (_prediction(),))
    checkpoints = []
    discovered = discover_root_locators(_document())
    with pytest.raises(ValueError, match="one prediction for each locator"):
        read_root_fields(discovered, ml_cite=CONFIG, checkpoint=checkpoints.append)
    assert all(not item.ml_field_reading for item in checkpoints[-1].full_locators)
    assert ML_ROOT_FIELDS_SUBSTAGE not in checkpoints[-1].substage_runs


def test_empty_filing_records_an_ml_boundary_without_loading_model(monkeypatch):
    _no_inference(monkeypatch)
    result = grow_roots(_document("No citations."), ml_cite=CONFIG)
    assert ML_ROOT_FIELDS_SUBSTAGE in result.substage_runs
    assert grow_roots(result.get_substage(ML_ROOT_FIELDS_SUBSTAGE)) == result


def test_can_opt_into_ml_at_a_saved_rule_checkpoint(monkeypatch):
    _install_reader(monkeypatch, (_prediction(court=_span("2d Cir."), date=_span("2000")), _prediction()))
    initial = grow_roots(_document())
    saved = initial.get_substage(COLOCATIONS)
    rules = ExtractionRules(post_locator_window=1)

    result = grow_roots(saved, ml_cite=CONFIG, rules=rules)
    assert result.get_substage(COLOCATIONS) == saved
    assert result.full_locators[0].court[-1].quote == "2d Cir."
    assert result.full_locators[0].date[-1].quote == "2000"
    assert result.full_locators[0].pin_cite is None


def test_resumed_ml_checkpoint_requires_predictions(monkeypatch):
    _no_inference(monkeypatch)
    saved = grow_roots(_document()).get_substage(COLOCATIONS)
    incomplete = saved.complete_substage(ML_ROOT_FIELDS_SUBSTAGE)

    with pytest.raises(ValueError, match="missing its citation prediction"):
        grow_roots(incomplete)
