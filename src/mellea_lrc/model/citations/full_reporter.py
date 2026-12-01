"""Full citation occurrences identified by a reporter locator."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import Field, model_validator

from mellea_lrc.model.citations.fields import FullReporterLocator
from mellea_lrc.model.citations.full import FullCitation
from mellea_lrc.model.citations.history import Node
from mellea_lrc.model.citations.kind import FullCitationKind
from mellea_lrc.model.citations.reporter_lookup import (
    ReporterExactCandidateDocket,
    ReporterExactDocket,
    ReporterExactLookup,
    ReporterExactLookupOutcome,
    ReporterExactLookupQuery,
)
from mellea_lrc.model.span import Span


class FullReporterCitation(FullCitation):
    """A reporter occurrence with an exact locator and contextual field histories."""

    kind: Literal[FullCitationKind.REPORTER] = FullCitationKind.REPORTER
    locator: Annotated[tuple[FullReporterLocator, ...], Field(min_length=1)]
    reporter_exact_lookup: ReporterExactLookup | None = None
    reporter_exact_docket: ReporterExactDocket | None = None
    reporter_exact_candidate_dockets: tuple[ReporterExactCandidateDocket, ...] = ()

    _same_node_fields: ClassVar[frozenset[str]] = frozenset({"reporter_exact_candidate_dockets"})

    def with_reporter_exact_lookup(self, result: ReporterExactLookup) -> Self:
        """Save the exact lookup response at its decision node."""
        if result.node_id != self._decision_node_id():
            raise ValueError("Reporter lookup must point to the current decision node")
        if self.reporter_exact_lookup is not None:
            raise ValueError("Reporter lookup is already recorded")
        return self._with_log(reporter_exact_lookup=result)

    def with_reporter_exact_docket(self, result: ReporterExactDocket) -> Self:
        """Save the sole candidate's linked docket response."""
        if result.node_id != self._decision_node_id():
            raise ValueError("Reporter docket must point to the current decision node")
        if self.reporter_exact_docket is not None:
            raise ValueError("Reporter docket is already recorded")
        return self._with_log(reporter_exact_docket=result)

    def with_reporter_exact_candidate_docket(self, result: ReporterExactCandidateDocket) -> Self:
        """Save linked evidence for one candidate of an ambiguous lookup."""
        if result.node_id != self._decision_node_id():
            raise ValueError("Reporter candidate docket must point to the current decision node")
        return self._with_log(
            reporter_exact_candidate_dockets=(*self.reporter_exact_candidate_dockets, result)
        )

    @property
    def locator_span(self) -> Span:
        return self.locator[0].span

    @classmethod
    def from_locator(
        cls,
        *,
        citation_id: str,
        substage: str,
        source: str,
        span: Span,
    ) -> Self:
        """Create one grounded locator at the citation's creation node."""
        node = Node(id=f"{citation_id}:node:0", substage=substage)
        return cls(
            id=citation_id,
            nodes=(node,),
            locator=(FullReporterLocator.from_source(source, span, node_id=node.id),),
        )

    @model_validator(mode="after")
    def _validate_locator(self) -> Self:
        initial = self.locator[0]
        if initial.node_id != self.nodes[0].id:
            raise ValueError("Reporter citation locator must belong to its creation node")
        if any(reading.span != initial.span or reading.quote != initial.quote for reading in self.locator):
            raise ValueError("Reporter locator history must retain its original source site")
        return self

    @model_validator(mode="after")
    def _validate_reporter_evidence(self) -> Self:
        lookup = self.reporter_exact_lookup
        if lookup is not None:
            reading = self.locator[-1]
            if reading.normalizable:
                locator = reading.get_normalized()
                expected = ReporterExactLookupQuery(
                    volume=locator.volume, edition=locator.edition, page=locator.page
                )
                if lookup.query != expected:
                    raise ValueError("Reporter lookup must query the citation's normalized locator")
            elif lookup.outcome is not ReporterExactLookupOutcome.UNNORMALIZABLE:
                raise ValueError("An unnormalizable reporter locator cannot be queried")

        docket = self.reporter_exact_docket
        positions = {node.id: index for index, node in enumerate(self.nodes)}
        if docket is not None:
            if (
                lookup is None
                or lookup.outcome is not ReporterExactLookupOutcome.UNIQUE
                or lookup.response is None
                or lookup.response.clusters[0].docket_id != docket.docket_id
            ):
                raise ValueError("Reporter docket must belong to the unique lookup cluster")
            if positions[docket.node_id] <= positions[lookup.node_id]:
                raise ValueError("Reporter docket must follow exact lookup")

        candidate_indices = set()
        for candidate in self.reporter_exact_candidate_dockets:
            if (
                lookup is None
                or lookup.outcome is not ReporterExactLookupOutcome.AMBIGUOUS
                or lookup.response is None
                or candidate.candidate_index >= len(lookup.response.clusters)
                or lookup.response.clusters[candidate.candidate_index].docket_id != candidate.docket_id
            ):
                raise ValueError("Candidate docket must belong to the indexed lookup cluster")
            if positions[candidate.node_id] <= positions[lookup.node_id]:
                raise ValueError("Candidate docket must follow exact lookup")
            if candidate.candidate_index in candidate_indices:
                raise ValueError("Candidate dockets must have distinct indices")
            candidate_indices.add(candidate.candidate_index)
        return self
