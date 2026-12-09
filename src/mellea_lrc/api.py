"""Compose native citation extraction and verification from saved checkpoints."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from pathlib import Path

from mellea_lrc.extraction.attribute_short_citations import SUBSTAGE as SHORT_ATTRIBUTION
from mellea_lrc.extraction.attribute_short_citations import attribute_short_citations
from mellea_lrc.extraction.discover_short_citations import SUBSTAGE as SHORT_DISCOVERY
from mellea_lrc.extraction.discover_short_citations import discover_short_citations
from mellea_lrc.extraction.field_readers.ml_cite.models import MLReaderConfig
from mellea_lrc.model.citations.reporter_page_resolution import RESOLVE_REPORTER_PAGES
from mellea_lrc.model.document import Document
from mellea_lrc.model.execution import GROW_ROOTS_STAGES
from mellea_lrc.model.preprocessed_document import PreprocessedDocument
from mellea_lrc.preprocessing import preprocess
from mellea_lrc.workflows.grow_roots import Checkpoint, discover_root_locators_with_docket_review, grow_roots
from mellea_lrc.workflows.index_reporter_root_opinion_pages import index_reporter_root_opinion_pages
from mellea_lrc.workflows.prepare_citation_evidence import prepare_citation_evidence
from mellea_lrc.workflows.reassign_docket_roots import reassign_docket_roots
from mellea_lrc.workflows.resolve_reporter_citation_pages import resolve_reporter_citation_pages
from mellea_lrc.workflows.retrieve_reporter_root_opinions import retrieve_reporter_root_opinions
from mellea_lrc.workflows.review_citation_content import review_citation_content
from mellea_lrc.workflows.review_short_citations import review_short_citations
from mellea_lrc.workflows.select_reporter_citation_opinions import select_reporter_citation_opinions
from mellea_lrc.workflows.validate_root_identities import validate_root_identities


def read_native_document(source: Path | str) -> Document:
    """Convert an existing rendering to native form. A string is literal text."""
    rendered = PreprocessedDocument.model_validate(asdict(preprocess(source)))
    return Document.from_preprocessed(rendered)


async def validate_native_document(
    document: Document,
    *,
    include_content: bool = True,
    retrospective_date: date | None = None,
    ml_cite: MLReaderConfig | None = None,
    checkpoint: Checkpoint | None = None,
) -> Document:
    """Run or resume native verification from a completed Document boundary."""
    if GROW_ROOTS_STAGES[0].name not in document.stage_runs:
        document = await discover_root_locators_with_docket_review(document, checkpoint=checkpoint)
    document = grow_roots(document, ml_cite=ml_cite, checkpoint=checkpoint)
    document = await reassign_docket_roots(document, checkpoint=checkpoint)
    document = await validate_root_identities(
        document, retrospective_date=retrospective_date, checkpoint=checkpoint
    )
    if SHORT_DISCOVERY not in document.substage_runs:
        document = discover_short_citations(document)
        if checkpoint is not None:
            checkpoint(document)
    if SHORT_ATTRIBUTION not in document.substage_runs:
        document = attribute_short_citations(document)
        if checkpoint is not None:
            checkpoint(document)
    document = await review_short_citations(document, checkpoint=checkpoint)
    if not include_content:
        return document

    document = retrieve_reporter_root_opinions(document, checkpoint=checkpoint)
    document = index_reporter_root_opinion_pages(document, checkpoint=checkpoint)
    if RESOLVE_REPORTER_PAGES not in document.substage_runs:
        document = resolve_reporter_citation_pages(document, checkpoint=checkpoint)
    document = await select_reporter_citation_opinions(document, checkpoint=checkpoint)
    document = await prepare_citation_evidence(document, checkpoint=checkpoint)

    return await review_citation_content(document, checkpoint=checkpoint)
