"""Record one source-grounded ML prediction for each full locator."""

from mellea_lrc.extraction.field_readers.ml_cite import MLReaderConfig, get_ml_reader
from mellea_lrc.extraction.resolve_colocations import SUBSTAGE as COLOCATIONS
from mellea_lrc.model.citations.ml_field_reading import MLFieldReading
from mellea_lrc.model.document import Document
from mellea_lrc.model.execution import ML_ROOT_FIELDS_SUBSTAGE


def predict_root_fields_ml(document: Document, *, config: MLReaderConfig) -> Document:
    """Save one batch so downstream field stages can replay its raw spans."""
    if ML_ROOT_FIELDS_SUBSTAGE in document.substage_runs:
        raise ValueError(f"Substage already completed: {ML_ROOT_FIELDS_SUBSTAGE}")
    if COLOCATIONS not in document.substage_runs:
        raise ValueError("Resolve colocations before predicting ML fields")
    citations = document.full_locators
    if not citations:
        return document.complete_substage(ML_ROOT_FIELDS_SUBSTAGE)
    locators = tuple(citation.locator_span for citation in citations)
    predictions = get_ml_reader(config).predict_many(document.text, locators)
    if len(predictions) != len(citations):
        raise ValueError("ML field reader must return one prediction for each locator")
    for locator, prediction in zip(locators, predictions, strict=True):
        prediction.validate_source(document.text, locator)
        if (prediction.model_id, prediction.revision, prediction.variant) != (
            config.model_id,
            config.revision,
            config.variant,
        ):
            raise ValueError("ML field prediction must match the configured checkpoint")

    for citation, prediction in zip(citations, predictions, strict=True):
        recorded = citation.record(ML_ROOT_FIELDS_SUBSTAGE)
        reading = MLFieldReading(node_id=recorded.nodes[-1].id, prediction=prediction)
        document = document.replace_citation(recorded.with_ml_field_reading(reading))
    return document.complete_substage(ML_ROOT_FIELDS_SUBSTAGE)
