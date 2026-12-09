"""Written short-form citation occurrences before root attribution."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, ClassVar, Literal, Self, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mellea_lrc.matching.review_grounding import quote_matches
from mellea_lrc.model.citations.citation import Citation
from mellea_lrc.model.citations.fields.base import NotStatedField
from mellea_lrc.model.citations.fields.case_name import CaseNameField
from mellea_lrc.model.citations.fields.pin_cite import PinCiteField
from mellea_lrc.model.citations.fields.short_forms import IdField, SupraField
from mellea_lrc.model.citations.fields.short_reporter import ShortReporterLocator
from mellea_lrc.model.citations.history import Node, RelationshipUpdate
from mellea_lrc.model.citations.kind import ShortCitationKind
from mellea_lrc.model.citations.review import FieldReviewAction
from mellea_lrc.model.citations.short_review import REVIEW_SHORT_CITATIONS, ShortCitationReview
from mellea_lrc.model.span import Span
from mellea_lrc.parsing.pin_cite import reference_pin_after

ShortLocator: TypeAlias = ShortReporterLocator | IdField | SupraField | CaseNameField


class AttributionResult(StrEnum):
    ATTACHED = "attached"
    UNRESOLVED = "unresolved"


class LeafAttribution(BaseModel):
    """Rule decision and candidates retained on a short citation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    candidate_root_ids: tuple[str, ...]
    result: AttributionResult
    reason: str

    @model_validator(mode="after")
    def _validate_decision(self) -> Self:
        if len(set(self.candidate_root_ids)) != len(self.candidate_root_ids):
            raise ValueError("Leaf attribution candidates must be unique")
        if not self.reason.strip():
            raise ValueError("Leaf attribution needs a reason")
        return self


class ShortCitation(Citation):
    """An exact written site with decision-node history and an optional pinpoint."""

    _creation_fields: ClassVar[frozenset[str]] = frozenset({"locator", "pin_cite"})
    _locator_model: ClassVar[type[ShortLocator]]

    locator: Annotated[tuple[ShortLocator, ...], Field(min_length=1)]
    root_id: tuple[RelationshipUpdate[str | None], ...] = ()
    attributions: tuple[LeafAttribution, ...] = ()
    short_reviews: tuple[ShortCitationReview, ...] = ()

    def with_attribution(self, candidates: tuple[str, ...], reason: str, *, root_id: str | None) -> Self:
        """Save the candidates and attachment under the same decision node."""
        node_id = self._decision_node_id()
        result = AttributionResult.ATTACHED if root_id is not None else AttributionResult.UNRESOLVED
        return self._with_log(
            root_id=(*self.root_id, RelationshipUpdate(value=root_id, node_id=node_id)),
            attributions=(
                *self.attributions,
                LeafAttribution(node_id=node_id, candidate_root_ids=candidates, result=result, reason=reason),
            ),
        )

    def with_short_review(self, review: ShortCitationReview) -> Self:
        """Save the model outcome with its original evidence and decision node."""
        if review.node_id != self._decision_node_id():
            raise ValueError("Short review must point to the current decision node")
        return self._with_log(short_reviews=(*self.short_reviews, review))

    @model_validator(mode="after")
    def _validate_short_reviews(self) -> Self:
        if not self.short_reviews:
            return self
        if len(self.short_reviews) != 1:
            raise ValueError("A short citation can have only one model review")
        (review,) = self.short_reviews
        if not any(
            node.id == review.node_id and node.substage == REVIEW_SHORT_CITATIONS for node in self.nodes
        ):
            raise ValueError("Short review must belong to its review substage")
        attribution = next((item for item in self.attributions if item.node_id == review.node_id), None)
        reading = next((item for item in self.root_id if item.node_id == review.node_id), None)
        decision = review.decision
        if decision is None:
            if attribution is not None or reading is not None:
                raise ValueError("A failed review cannot change attribution")
        else:
            root = review.candidate_root_ids[decision.root_index] if decision.root_index is not None else None
            if (
                attribution is None
                or attribution.candidate_root_ids != review.candidate_root_ids
                or attribution.reason != decision.reason
                or reading is None
                or reading.value != root
            ):
                raise ValueError("Short attribution must agree with its saved model decision")
        for field in ("case_name", "pin_cite"):
            field_reading = next(
                (entry for entry in getattr(self, field) or () if entry.node_id == review.node_id), None
            )
            correction = getattr(decision, field) if decision is not None else None
            action = correction.action if correction is not None else FieldReviewAction.KEEP
            if action is FieldReviewAction.REPLACE:
                window = getattr(review, f"{field}_window")
                quote = correction.quote or ""
                if (
                    field_reading is None
                    or isinstance(field_reading, NotStatedField)
                    or window is None
                    or not window.start <= field_reading.span.start < field_reading.span.end <= window.end
                    or (field == "pin_cite" and field_reading.span != window)
                    or not any(
                        match.span() == (0, len(field_reading.quote))
                        for match in quote_matches(quote, field_reading.quote)
                    )
                ):
                    raise ValueError("A reviewed replacement must ground in its saved filing window")
            elif action is FieldReviewAction.NOT_STATED:
                if not isinstance(field_reading, NotStatedField):
                    raise ValueError("A reviewed absence requires an explicit absent reading")
            elif field_reading is not None:
                raise ValueError("Only an accepted correction can append a reviewed field reading")
        return self

    @model_validator(mode="after")
    def _validate_attribution(self) -> Self:
        roots = {update.node_id: update.value for update in self.root_id}
        for decision in self.attributions:
            if decision.node_id not in roots:
                raise ValueError("Leaf attribution needs a root assignment at its decision node")
            root_id = roots[decision.node_id]
            if decision.result is AttributionResult.ATTACHED:
                if root_id not in decision.candidate_root_ids:
                    raise ValueError("Leaf attribution must attach a listed candidate")
            elif root_id is not None:
                raise ValueError("Unresolved leaf attribution cannot attach a root")
        return self

    @property
    def site_span(self) -> Span:
        return self.locator[0].span

    @classmethod
    def from_source(
        cls, *, citation_id: str, source: str, span: Span, substage: str, pin_span: Span | None = None
    ) -> Self:
        """Read the locator and optional pinpoint at the citation's creation node."""
        node = Node(id=f"{citation_id}:node:0", substage=substage)
        locator = cls._locator_model.from_source(source, span, node_id=node.id)
        pins = (
            (PinCiteField.from_source(source, pin_span, node_id=node.id),) if pin_span is not None else None
        )
        return cls(id=citation_id, nodes=(node,), locator=(locator,), pin_cite=pins)

    @model_validator(mode="after")
    def _validate_locator(self) -> Self:
        initial = self.locator[0]
        if initial.node_id != self.nodes[0].id:
            raise ValueError("Short citation locator must belong to its creation node")
        if any(reading.span != initial.span or reading.quote != initial.quote for reading in self.locator):
            raise ValueError("Short citation locator history must retain its original source site")
        site = self.site_span
        for reading in self.pin_cite or ():
            if reading.node_id != initial.node_id:
                break
            if reading.span is not None and not (
                site.start <= reading.span.start < reading.span.end <= site.end
            ):
                raise ValueError("A discovered pinpoint must lie inside its short citation span")
        return self


class ShortReporterCitation(ShortCitation):
    """A written reporter short form such as `347 U.S. at 489`."""

    _locator_model = ShortReporterLocator
    kind: Literal[ShortCitationKind.REPORTER] = ShortCitationKind.REPORTER
    locator: Annotated[tuple[ShortReporterLocator, ...], Field(min_length=1)]


class IdCitation(ShortCitation):
    """A written Id. or Ibid. reference."""

    _locator_model = IdField
    kind: Literal[ShortCitationKind.ID] = ShortCitationKind.ID
    locator: Annotated[tuple[IdField, ...], Field(min_length=1)]


class SupraCitation(ShortCitation):
    """A written supra reference with a name fragment."""

    _locator_model = SupraField
    kind: Literal[ShortCitationKind.SUPRA] = ShortCitationKind.SUPRA
    locator: Annotated[tuple[SupraField, ...], Field(min_length=1)]


class ReferenceCitation(ShortCitation):
    """A written case name followed by an explicit pinpoint, such as `Alpha, at 489`."""

    _locator_model = CaseNameField
    _creation_fields = ShortCitation._creation_fields | {"case_name"}
    kind: Literal[ShortCitationKind.REFERENCE] = ShortCitationKind.REFERENCE
    locator: Annotated[tuple[CaseNameField, ...], Field(min_length=1)]

    @property
    def site_span(self) -> Span:
        name = self.locator[0].span
        if self.pin_cite and isinstance(self.pin_cite[0], PinCiteField):
            return Span(name.start, max(name.end, self.pin_cite[0].span.end))
        return name

    @classmethod
    def from_source(
        cls, *, citation_id: str, source: str, span: Span, substage: str, pin_span: Span | None = None
    ) -> Self:
        if pin_span is None:
            raise ValueError("A named reference needs a written pinpoint")
        node = Node(id=f"{citation_id}:node:0", substage=substage)
        name = CaseNameField.from_source(source, span, node_id=node.id)
        pin = PinCiteField.from_source(source, pin_span, node_id=node.id)
        citation = cls(id=citation_id, nodes=(node,), locator=(name,), case_name=(name,), pin_cite=(pin,))
        citation.validate_source(source)
        return citation

    @model_validator(mode="after")
    def _validate_reference(self) -> Self:
        name = self.locator[0]
        if not self.case_name or self.case_name[0] != name:
            raise ValueError("A named reference needs its written name at the creation node")
        pin = self.pin_cite[0] if self.pin_cite else None
        if not isinstance(pin, PinCiteField) or pin.node_id != name.node_id or pin.span.start < name.span.end:
            raise ValueError("A named reference needs a following pinpoint at the creation node")
        return self

    def validate_source(self, source: str) -> None:
        super().validate_source(source)
        assert self.pin_cite and isinstance(self.pin_cite[0], PinCiteField)
        name = self.locator[0].span
        pin = self.pin_cite[0].span
        if reference_pin_after(source, name.end, pin.end) != (pin.start, pin.end):
            raise ValueError("A named reference needs an explicit pinpoint immediately after its name")
