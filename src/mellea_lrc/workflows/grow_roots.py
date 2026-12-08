"""Discover, read, and group full citation occurrences."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from mellea_lrc.config.extraction import ExtractionRules, stable
from mellea_lrc.extraction import (
    find_docket_locators,
    find_full_reporter_locators,
    form_roots,
    resolve_case_names,
    resolve_colocations,
    resolve_courts,
    resolve_dates,
    resolve_docket_entries,
    resolve_pin_cites,
)
from mellea_lrc.extraction.field_readers.ml_cite import MLReaderConfig
from mellea_lrc.extraction.hunt_docket_locators import DocketLocatorReviewer, hunt_docket_locators
from mellea_lrc.extraction.predict_root_fields_ml import predict_root_fields_ml
from mellea_lrc.model.document import Document
from mellea_lrc.model.execution import (
    DOCKET_LOCATOR_REVIEW_SUBSTAGE,
    GROW_ROOTS_RUNS,
    GROW_ROOTS_STAGES,
    ML_ROOT_FIELDS_BEFORE,
    ML_ROOT_FIELDS_SUBSTAGE,
    StageDefinition,
    grow_roots_runs,
)

Checkpoint = Callable[[Document], None]
_DISCOVERY, _READING, _GROUPING = GROW_ROOTS_STAGES
_DISCOVERY_WRITERS = (find_full_reporter_locators, find_docket_locators)
_ML_POSITION = _READING.substages.index(ML_ROOT_FIELDS_BEFORE)


def _require_resume_prefix(document: Document) -> None:
    completed = grow_roots_runs(document.runs)
    if completed != GROW_ROOTS_RUNS[: len(completed)]:
        raise ValueError("grow_roots requires an ordered workflow checkpoint")
    if document._pending_substages():
        raise ValueError("Resume grow_roots from a completed substage checkpoint")


def _require_stage_open(document: Document, stage: StageDefinition) -> None:
    _require_resume_prefix(document)
    if stage.name in document.stage_runs:
        raise ValueError(f"Stage already completed: {stage.name}")
    if len(document.stage_runs) != GROW_ROOTS_STAGES.index(stage):
        raise ValueError(f"Complete the preceding stages before {stage.name}")


def _run_substages(
    document: Document,
    substages: tuple[str, ...],
    writers: tuple[Callable[[Document], Document], ...],
    checkpoint: Checkpoint | None,
) -> Document:
    for substage, write in zip(substages, writers, strict=True):
        if substage in document.substage_runs:
            continue
        document = write(document)
        if checkpoint is not None:
            checkpoint(document)
    return document


def _finish_stage(document: Document, stage: StageDefinition, checkpoint: Checkpoint | None) -> Document:
    document = document.complete_stage(stage.name)
    if checkpoint is not None:
        checkpoint(document)
    return document


def _run_stage(
    document: Document,
    stage: StageDefinition,
    writers: tuple[Callable[[Document], Document], ...],
    checkpoint: Checkpoint | None,
    *,
    substages: tuple[str, ...] | None = None,
) -> Document:
    _require_stage_open(document, stage)
    document = _run_substages(document, substages or stage.substages, writers, checkpoint)
    return _finish_stage(document, stage, checkpoint)


def discover_root_locators(document: Document, *, checkpoint: Checkpoint | None = None) -> Document:
    """Discover full reporter and docket occurrences in the source."""
    return _run_stage(document, _DISCOVERY, _DISCOVERY_WRITERS, checkpoint)


async def discover_root_locators_with_docket_review(
    document: Document,
    *,
    reviewer: DocketLocatorReviewer | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Discover rule locators and review uncovered docket sites before field reading."""
    _require_stage_open(document, _DISCOVERY)
    document = _run_substages(document, _DISCOVERY.substages, _DISCOVERY_WRITERS, checkpoint)
    if DOCKET_LOCATOR_REVIEW_SUBSTAGE not in document.substage_runs:
        document = await hunt_docket_locators(document, reviewer=reviewer)
        if checkpoint is not None:
            checkpoint(document)
    return _finish_stage(document, _DISCOVERY, checkpoint)


def _reuse_ml_predictions(document: Document, ml_cite: MLReaderConfig | None) -> bool:
    if ML_ROOT_FIELDS_SUBSTAGE not in document.substage_runs:
        if ml_cite is not None and ML_ROOT_FIELDS_BEFORE in document.substage_runs:
            raise ValueError("Rewind before case-name resolution to enable ML-cite")
        return False

    for citation in document.full_locators:
        reading = citation.ml_field_reading
        if reading is None or not any(
            node.id == reading.node_id and node.substage == ML_ROOT_FIELDS_SUBSTAGE for node in citation.nodes
        ):
            raise ValueError("ML-cite checkpoint is missing its citation prediction")
        prediction = reading.prediction
        if ml_cite is not None and (prediction.model_id, prediction.revision, prediction.variant) != (
            ml_cite.model_id,
            ml_cite.revision,
            ml_cite.variant,
        ):
            raise ValueError("Rewind before ML-cite prediction to change checkpoints")
    return True


def read_root_fields(
    document: Document,
    rules: ExtractionRules | None = None,
    *,
    ml_cite: MLReaderConfig | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Read grounded citation fields, optionally beginning with ML-cite suggestions."""
    config = rules or stable()
    reuse_ml = _reuse_ml_predictions(document, ml_cite)
    use_ml = reuse_ml or ml_cite is not None
    writers = (
        resolve_docket_entries,
        partial(resolve_colocations, rules=config),
        partial(resolve_case_names, rules=config, use_ml=use_ml),
        partial(resolve_courts, rules=config, use_ml=use_ml),
        partial(resolve_dates, rules=config, use_ml=use_ml),
        partial(resolve_pin_cites, rules=config),
    )
    substages = _READING.substages
    if ml_cite is not None and not reuse_ml:
        writers = (
            *writers[:_ML_POSITION],
            partial(predict_root_fields_ml, config=ml_cite),
            *writers[_ML_POSITION:],
        )
        substages = (*substages[:_ML_POSITION], ML_ROOT_FIELDS_SUBSTAGE, *substages[_ML_POSITION:])
    return _run_stage(document, _READING, writers, checkpoint, substages=substages)


def form_root_groups(document: Document, *, checkpoint: Checkpoint | None = None) -> Document:
    """Assign each occurrence to its representative citation root."""
    return _run_stage(document, _GROUPING, (form_roots,), checkpoint)


def grow_roots(
    document: Document,
    *,
    rules: ExtractionRules | None = None,
    ml_cite: MLReaderConfig | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Run the three root extraction stages or resume from a committed boundary."""
    _require_resume_prefix(document)
    if _DISCOVERY.name not in document.stage_runs:
        document = discover_root_locators(document, checkpoint=checkpoint)
    if _READING.name not in document.stage_runs:
        document = read_root_fields(document, rules, ml_cite=ml_cite, checkpoint=checkpoint)
    else:
        _reuse_ml_predictions(document, ml_cite)
    if _GROUPING.name not in document.stage_runs:
        document = form_root_groups(document, checkpoint=checkpoint)
    return document
