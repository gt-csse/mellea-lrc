"""Validate native pinpoint resolution links at their historical substage."""

from mellea_lrc.model.citations import (
    CitationVariant,
    FullReporterCitation,
    IdCitation,
    ShortReporterCitation,
)
from mellea_lrc.model.citations.fields.pin_cite import PinCiteField
from mellea_lrc.model.citations.reporter_page_resolution import (
    MAX_PINPOINT_LABELS,
    RESOLVE_REPORTER_PAGES,
    ReporterPageResolutionOutcome,
    match_indexed_page,
)


def validate_reporter_page_resolutions(
    citations: tuple[CitationVariant, ...], substage_runs: tuple[str, ...]
) -> None:
    """Check historical page, root, and reading pointers after loading."""
    resolutions = tuple(
        (citation, result) for citation in citations for result in citation.reporter_page_resolutions
    )
    if not resolutions:
        return
    by_id = {citation.id: citation for citation in citations}
    substages = {name: position for position, name in enumerate(substage_runs)}
    pending = len(substages)
    cutoff = substages.get(RESOLVE_REPORTER_PAGES, pending)
    nodes = {node.id: node.substage for citation in citations for node in citation.nodes}

    def precedes(node_id: str) -> bool:
        return substages.get(nodes[node_id], pending) < cutoff

    def latest_before(history):
        return next(
            (
                (offset, history[offset])
                for offset in reversed(range(len(history)))
                if precedes(history[offset].node_id)
            ),
            None,
        )

    def attached_root(citation: CitationVariant) -> str | None:
        assignment = latest_before(citation.root_id)
        return assignment[1].value if assignment is not None else None

    for citation, result in resolutions:
        if nodes[result.node_id] != RESOLVE_REPORTER_PAGES:
            raise ValueError("Page resolution must belong to its resolution substage")
        root = by_id.get(result.root_id)
        if (
            not isinstance(root, FullReporterCitation)
            or attached_root(citation) != root.id
            or attached_root(root) != root.id
        ):
            raise ValueError("Page resolution must refer to the citation's attached reporter root")
        index = root.reporter_root_opinion_page_index
        if index is None or index.node_id != result.page_index_node_id or not precedes(index.node_id):
            raise ValueError("Page resolution requires its reporter root's earlier page index")

        locator_source = by_id.get(result.locator_citation_id)
        if (
            not isinstance(locator_source, (FullReporterCitation, ShortReporterCitation))
            or attached_root(locator_source) != root.id
        ):
            raise ValueError("Page resolution must refer to a reporter locator in the same root family")
        if (
            isinstance(citation, (FullReporterCitation, ShortReporterCitation))
            and locator_source.id != citation.id
        ):
            raise ValueError("A written reporter occurrence must use its own locator")
        if (
            not isinstance(citation, (FullReporterCitation, ShortReporterCitation, IdCitation))
            and locator_source.id != root.id
        ):
            raise ValueError("A named reference must use its attached reporter root's locator")
        locator = latest_before(locator_source.locator)
        if locator is None or locator[0] != result.locator_reading_index:
            raise ValueError("Page resolution must use the historical reporter locator reading")

        own_pin = latest_before(citation.pin_cite or ())
        has_written_pin = own_pin is not None and isinstance(own_pin[1], PinCiteField)
        if has_written_pin and result.pin_citation_id != citation.id:
            raise ValueError("An occurrence with a written pinpoint must use its own reading")
        if result.pin_citation_id is None:
            continue
        pin_source = by_id.get(result.pin_citation_id)
        if pin_source is None or attached_root(pin_source) != root.id:
            raise ValueError("Page resolution must refer to a pinpoint in the same root family")
        if pin_source.id != citation.id and (
            not isinstance(citation, IdCitation) or pin_source.site_span.start >= citation.site_span.start
        ):
            raise ValueError("An inherited pinpoint requires an earlier same-root Id. antecedent")
        pin = latest_before(pin_source.pin_cite or ())
        if pin is None or pin[0] != result.pin_reading_index or not isinstance(pin[1], PinCiteField):
            raise ValueError("Page resolution must use the historical written pinpoint reading")

        locator_reading, pin_reading = locator[1], pin[1]
        if not locator_reading.normalizable or not pin_reading.normalizable:
            if result.outcome is not ReporterPageResolutionOutcome.UNNORMALIZABLE:
                raise ValueError("Unnormalizable pinpoint sources cannot establish page candidates")
            continue
        targets = pin_reading.get_normalized()
        if sum(target.last - target.first + 1 for target in targets) > MAX_PINPOINT_LABELS:
            if result.outcome is not ReporterPageResolutionOutcome.RANGE_TOO_LARGE:
                raise ValueError("An oversized pinpoint range cannot establish page candidates")
            continue
        labels = tuple(
            (target_index, label, target.kind)
            for target_index, target in enumerate(targets)
            for label in range(target.first, target.last + 1)
        )
        if tuple((page.target_index, page.label, page.kind) for page in result.pages) != labels:
            raise ValueError("Page candidates must reflect every requested pinpoint label")
        normalized = locator_reading.get_normalized()
        opinions = {opinion.opinion_id: opinion for opinion in index.opinions}
        for requested_page in result.pages:
            for reference in requested_page.candidates:
                opinion = opinions.get(reference.opinion_id)
                if opinion is None or reference.page_index >= len(opinion.pages):
                    raise ValueError("Page resolution references an unavailable opinion page")
                confirmed = match_indexed_page(
                    opinion.pages[reference.page_index],
                    label=requested_page.label,
                    kind=requested_page.kind,
                    volume=normalized.volume,
                    edition=normalized.edition,
                )
                if confirmed is None or confirmed != reference.pagination_confirmed:
                    raise ValueError("Page candidate must agree with the cited pagination and reporter")
