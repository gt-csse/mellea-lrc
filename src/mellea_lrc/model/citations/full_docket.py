"""Full citation occurrences identified by a docket locator."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from mellea_lrc.model.citations.docket_lookup import DocketLookup
from mellea_lrc.model.citations.docket_review import COURTLISTENER_REVIEW, GOVINFO_REVIEW, DocketModelReview
from mellea_lrc.model.citations.docket_root_review import SUBSTAGE as ROOT_REVIEW
from mellea_lrc.model.citations.docket_root_review import DocketRootReview
from mellea_lrc.model.citations.fields import DocketEntryField, FullDocketLocator
from mellea_lrc.model.citations.full import FullCitation
from mellea_lrc.model.citations.govinfo_lookup import GovInfoDocketLookup
from mellea_lrc.model.citations.history import Node
from mellea_lrc.model.citations.kind import FullCitationKind
from mellea_lrc.model.span import Span


class FullDocketCitation(FullCitation):
    """A docket occurrence retaining locator and adjacent entry readings."""

    kind: Literal[FullCitationKind.DOCKET] = FullCitationKind.DOCKET
    locator: Annotated[tuple[FullDocketLocator, ...], Field(min_length=1)]
    docket_entry: tuple[DocketEntryField, ...] = ()
    docket_lookup: DocketLookup | None = None
    govinfo_docket_lookup: GovInfoDocketLookup | None = None
    docket_lookup_review: DocketModelReview | None = None
    govinfo_docket_review: DocketModelReview | None = None
    docket_root_review: DocketRootReview | None = None

    def with_docket_root_review(self, review: DocketRootReview) -> Self:
        """Save a partition review under the first candidate's current node."""
        if (
            self.docket_root_review is not None
            or review.node_id != self._decision_node_id()
            or self.nodes[-1].substage != ROOT_REVIEW
        ):
            raise ValueError("Docket root review requires an unused reassignment node")
        return self._with_log(docket_root_review=review)

    def with_docket_review(self, review: DocketModelReview) -> Self:
        """Append the result for the current provider review node."""
        if review.node_id != self._decision_node_id():
            raise ValueError("A docket review must point to its current decision node")
        substage = self.nodes[-1].substage
        if substage == COURTLISTENER_REVIEW and self.docket_lookup_review is None:
            return self._with_log(docket_lookup_review=review)
        if substage == GOVINFO_REVIEW and self.govinfo_docket_review is None:
            return self._with_log(govinfo_docket_review=review)
        raise ValueError("A docket review requires an unused provider review node")

    def with_docket_lookup(self, result: DocketLookup) -> Self:
        """Record CourtListener search evidence at the current decision node."""
        if result.node_id != self._decision_node_id():
            raise ValueError("Docket lookup must point to the current decision node")
        if self.docket_lookup is not None:
            raise ValueError("Docket lookup is already recorded")
        return self._with_log(docket_lookup=result)

    def with_govinfo_docket_lookup(self, result: GovInfoDocketLookup) -> Self:
        """Record GovInfo search evidence at the current decision node."""
        if result.node_id != self._decision_node_id():
            raise ValueError("GovInfo lookup must point to the current decision node")
        if self.govinfo_docket_lookup is not None:
            raise ValueError("GovInfo lookup is already recorded")
        return self._with_log(govinfo_docket_lookup=result)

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
        number_span: Span,
    ) -> Self:
        """Create one grounded docket locator at the citation's creation node."""
        node = Node(id=f"{citation_id}:node:0", substage=substage)
        return cls(
            id=citation_id,
            nodes=(node,),
            locator=(FullDocketLocator.from_source(source, span, number_span, node_id=node.id),),
        )

    def with_docket_entry(self, source: str, span: Span) -> Self:
        """Append an adjacent entry reading under the current decision node."""
        reading = DocketEntryField.from_source(source, span, node_id=self._decision_node_id())
        return self._with_log(docket_entry=(*self.docket_entry, reading))

    def with_docket_number(self, source: str, number_span: Span) -> Self:
        """Reread the number within the original locator, retaining prior readings."""
        reading = FullDocketLocator.from_source(
            source, self.locator_span, number_span, node_id=self._decision_node_id()
        )
        return self._with_log(locator=(*self.locator, reading))

    @model_validator(mode="after")
    def _validate_locator(self) -> Self:
        initial = self.locator[0]
        if initial.node_id != self.nodes[0].id:
            raise ValueError("Docket citation locator must belong to its creation node")
        if any(reading.span != initial.span or reading.quote != initial.quote for reading in self.locator):
            raise ValueError("Docket locator history must retain its original source site")
        return self

    @model_validator(mode="after")
    def _validate_docket_reviews(self) -> Self:
        nodes = {node.id: (index, node.substage) for index, node in enumerate(self.nodes)}
        root_review = self.docket_root_review
        if root_review is not None and (
            root_review.candidate_ids[0] != self.id or nodes[root_review.node_id][1] != ROOT_REVIEW
        ):
            raise ValueError("Docket root review must belong to its first candidate and reassignment node")
        for lookup, review, expected_substage in (
            (self.docket_lookup, self.docket_lookup_review, COURTLISTENER_REVIEW),
            (self.govinfo_docket_lookup, self.govinfo_docket_review, GOVINFO_REVIEW),
        ):
            if review is None:
                continue
            position, substage = nodes[review.node_id]
            if lookup is None or nodes[lookup.node_id][0] >= position or substage != expected_substage:
                raise ValueError("Docket review must follow its own provider's saved lookup")
            decision = review.decision
            if decision is not None and (
                decision.selected_candidate_index is not None
                and decision.selected_candidate_index not in lookup.shortlisted_candidate_indices
            ):
                raise ValueError("Docket review selected a candidate outside its saved shortlist")
        if self.govinfo_docket_review is not None:
            earlier = self.docket_lookup_review
            if (
                earlier is None
                or nodes[earlier.node_id][0] >= nodes[self.govinfo_docket_review.node_id][0]
                or (earlier.decision is not None and earlier.decision.selected_candidate_index is not None)
            ):
                raise ValueError("GovInfo review requires a prior CourtListener review with no selection")
        return self
