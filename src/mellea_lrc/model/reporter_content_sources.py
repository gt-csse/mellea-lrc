"""Ground review quotations and locations in a saved reporter opinion index."""

from __future__ import annotations

from dataclasses import dataclass

from mellea_lrc.matching.review_grounding import quote_matches
from mellea_lrc.model.citations import (
    CitationVariant,
    FullReporterCitation,
    IdCitation,
    ShortReporterCitation,
)
from mellea_lrc.model.citations.fields.pin_cite import PinCiteTarget
from mellea_lrc.model.citations.reporter_content_review import (
    CitationPageAssessment,
    GroundedOpinionPassage,
    OpinionEvidenceQuote,
    OpinionReviewScope,
    OpinionSupportResult,
    ReporterSupportDecision,
)
from mellea_lrc.model.citations.reporter_opinion import OpinionRetrievalOutcome
from mellea_lrc.model.citations.reporter_opinion_review import selected_reporter_pages
from mellea_lrc.model.citations.reporter_page_resolution import OpinionPageReference, match_indexed_page
from mellea_lrc.model.citations.reporter_pages import OpinionPage
from mellea_lrc.model.span import Span, is_within


@dataclass(frozen=True, slots=True)
class OpinionExcerpt:
    """A contiguous viewed region with locations in the cited reporter."""

    opinion_id: str
    opinion_type: str | None
    source_span: Span
    text: str
    pages: tuple[OpinionPage, ...]


@dataclass(frozen=True, slots=True)
class ReporterContentSources:
    scope: OpinionReviewScope
    excerpts: tuple[OpinionExcerpt, ...]
    complete: bool
    targets: tuple[PinCiteTarget, ...]
    selections: tuple[OpinionPageReference | None, ...]
    locator: str
    written_pinpoint: str

    def ground(self, decision: ReporterSupportDecision) -> tuple[GroundedOpinionPassage, ...]:
        self._validate_result(decision)
        return tuple(self._ground_quote(item) for item in decision.evidence)

    def check_passages(
        self, decision: ReporterSupportDecision, passages: tuple[GroundedOpinionPassage, ...]
    ) -> None:
        """Check stored excerpts against the exact reviewed text and source scope."""
        self._validate_result(decision)
        for evidence, passage in zip(decision.evidence, passages, strict=True):
            if evidence.opinion_id != passage.opinion_id or not any(
                match.span() == (0, len(passage.quote))
                for match in quote_matches(evidence.quote, passage.quote)
            ):
                raise ValueError("Saved opinion passage must match the model's cited quote")
            if not any(
                excerpt.opinion_id == passage.opinion_id
                and is_within(passage.span, (excerpt.source_span,))
                and excerpt.text[
                    passage.span.start - excerpt.source_span.start : passage.span.end
                    - excerpt.source_span.start
                ]
                == passage.quote
                for excerpt in self.excerpts
            ):
                raise ValueError("Saved opinion passage differs from its reviewed source span")

    def assess(self, passages: tuple[GroundedOpinionPassage, ...]) -> CitationPageAssessment:
        located = tuple(self._pages_at(passage) for passage in passages)
        found = tuple(dict.fromkeys(page for pages in located for page in pages))
        correct = None
        if any(
            target.footnote is None and _contains(target, page) for target in self.targets for page in found
        ):
            correct = True
        elif (
            passages
            and all(located)
            and self.scope is OpinionReviewScope.FULL_OPINION
            and self.complete
            and self.selections
            and all(page is not None and page.pagination_confirmed for page in self.selections)
            and not any(_contains(target, page) for target in self.targets for page in found)
        ):
            correct = False
        return CitationPageAssessment(
            pagination_available=any(excerpt.pages for excerpt in self.excerpts),
            correct_page=correct,
            found_pages=found,
        )

    def _validate_result(self, decision: ReporterSupportDecision) -> None:
        if self.scope is OpinionReviewScope.CITED_PAGES and decision.result is OpinionSupportResult.NOT_FOUND:
            raise ValueError("Cited pages alone cannot establish absence from the opinion. Use unavailable.")

    def _ground_quote(self, quote: OpinionEvidenceQuote) -> GroundedOpinionPassage:
        fallback = None
        for excerpt in self.excerpts:
            if excerpt.opinion_id != quote.opinion_id:
                continue
            for match in quote_matches(quote.quote, excerpt.text):
                span = Span(
                    excerpt.source_span.start + match.start(), excerpt.source_span.start + match.end()
                )
                passage = GroundedOpinionPassage(opinion_id=quote.opinion_id, quote=match.group(), span=span)
                if any(
                    _contains(target, page) for target in self.targets for page in self._pages_at(passage)
                ):
                    return passage
                if fallback is None:
                    fallback = passage
        if fallback is None:
            raise ValueError(
                f"Copy the opinion {quote.opinion_id} quote from one contiguous supplied excerpt"
            )
        return fallback

    def _pages_at(self, passage: GroundedOpinionPassage) -> tuple[PinCiteTarget, ...]:
        return tuple(
            PinCiteTarget(kind=page.kind, first=number, last=number)
            for excerpt in self.excerpts
            if excerpt.opinion_id == passage.opinion_id and passage.span.overlaps(excerpt.source_span)
            for page in excerpt.pages
            if passage.span.overlaps(page.span)
            and page.kind is not None
            and (number := _number(page)) is not None
        )


def current_selection_index(citation: CitationVariant, evidence_index: int) -> int | None:
    resolution_index = citation.reporter_content_evidence[evidence_index].resolution_index
    return next(
        (
            index
            for index, item in enumerate(citation.reporter_opinion_reviews)
            if item.resolution_index == resolution_index
        ),
        None,
    )


def reporter_content_sources(
    by_id: dict[str, CitationVariant],
    citation: CitationVariant,
    evidence_index: int,
    scope: OpinionReviewScope,
    selection_index: int | None,
) -> ReporterContentSources:
    """Recover the writings and ranges this occurrence may actually use."""
    evidence = citation.reporter_content_evidence[evidence_index]
    resolution = citation.reporter_page_resolutions[evidence.resolution_index]
    root = by_id[evidence.root_id]
    if not isinstance(root, FullReporterCitation):
        raise ValueError("Content evidence requires a reporter opinion root")
    index = root.reporter_root_opinion_page_index
    retrieval = root.reporter_root_opinion_retrieval
    if index is None or retrieval is None or index.node_id != resolution.page_index_node_id:
        raise ValueError("Content evidence requires its bound opinion index")
    locator_source = by_id[resolution.locator_citation_id]
    if not isinstance(locator_source, (FullReporterCitation, ShortReporterCitation)):
        raise ValueError("Content evidence requires its written reporter locator")
    locator_reading = locator_source.locator[resolution.locator_reading_index]
    locator = locator_reading.get_normalized()

    pin_source = by_id.get(resolution.pin_citation_id) if resolution.pin_citation_id is not None else None
    if pin_source is None or pin_source.pin_cite is None or resolution.pin_reading_index is None:
        raise ValueError("Content review requires a saved written or inherited pinpoint")
    pin = pin_source.pin_cite[resolution.pin_reading_index]
    decision = (
        citation.reporter_opinion_reviews[selection_index].decision if selection_index is not None else None
    )
    selections = selected_reporter_pages(resolution, decision)

    opinions = {opinion.opinion_id: opinion for opinion in index.opinions}
    types = {
        item.opinion_id: item.response.opinion_type if item.response is not None else None
        for item in retrieval.opinions
    }
    available = {identifier for identifier, opinion in opinions.items() if opinion.text.strip()}
    spans: dict[str, list[Span]] = {}
    if scope is OpinionReviewScope.CITED_PAGES:
        if selections and all(item is not None and item.opinion_id in available for item in selections):
            for page in selections:
                assert page is not None
                spans.setdefault(page.opinion_id, []).append(
                    opinions[page.opinion_id].pages[page.page_index].span
                )
    else:
        spans = {
            identifier: [Span(0, len(opinion.text))]
            for identifier, opinion in opinions.items()
            if identifier in available
        }

    excerpts = []
    for identifier in sorted(spans, key=int):
        opinion = opinions[identifier]
        markers = tuple(
            page
            for page in opinion.pages
            if page.kind is not None
            and (number := _number(page)) is not None
            and match_indexed_page(
                page, label=number, kind=page.kind, volume=locator.volume, edition=locator.edition
            )
            is True
        )
        for span in _merge(spans[identifier]):
            text = opinion.text[span.start : span.end]
            if text.strip():
                excerpts.append(
                    OpinionExcerpt(
                        opinion_id=identifier,
                        opinion_type=types[identifier],
                        source_span=span,
                        text=text,
                        pages=tuple(page for page in markers if page.span.overlaps(span)),
                    )
                )
    return ReporterContentSources(
        scope=scope,
        excerpts=tuple(excerpts),
        complete=bool(retrieval.opinions)
        and all(
            item.outcome is OpinionRetrievalOutcome.RETRIEVED and item.opinion_id in available
            for item in retrieval.opinions
        ),
        targets=pin.get_normalized(),
        selections=selections,
        locator=locator_reading.quote,
        written_pinpoint=pin.quote or "",
    )


def _number(page: OpinionPage) -> int | None:
    label = page.label.lstrip("*¶").strip()
    return int(label) if label.isascii() and label.isdecimal() and int(label) > 0 else None


def _contains(target: PinCiteTarget, page: PinCiteTarget) -> bool:
    return target.kind == page.kind and target.first <= page.first <= target.last


def _merge(spans: list[Span]) -> tuple[Span, ...]:
    merged: list[Span] = []
    for span in sorted(spans, key=lambda value: value.start):
        if merged and merged[-1].end >= span.start:
            merged[-1] = Span(merged[-1].start, max(merged[-1].end, span.end))
        else:
            merged.append(span)
    return tuple(merged)
