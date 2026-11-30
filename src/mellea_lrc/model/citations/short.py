"""Written short-form citation occurrences before root attribution."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self, TypeAlias

from pydantic import Field, model_validator

from mellea_lrc.model.citations.citation import Citation
from mellea_lrc.model.citations.fields.pin_cite import PinCiteField
from mellea_lrc.model.citations.fields.short_forms import IdField, SupraField
from mellea_lrc.model.citations.fields.short_reporter import ShortReporterLocator
from mellea_lrc.model.citations.history import Node
from mellea_lrc.model.citations.kind import ShortCitationKind
from mellea_lrc.model.span import Span

ShortLocator: TypeAlias = ShortReporterLocator | IdField | SupraField


class ShortCitation(Citation):
    """An exact written site with decision-node history and an optional pinpoint."""

    _creation_fields: ClassVar[frozenset[str]] = frozenset({"locator", "pin_cite"})
    _locator_model: ClassVar[type[ShortLocator]]

    locator: Annotated[tuple[ShortLocator, ...], Field(min_length=1)]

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
        for reading in self.pin_cite or ():
            if reading.node_id != initial.node_id:
                break
            if reading.span is not None and not (
                initial.span.start <= reading.span.start < reading.span.end <= initial.span.end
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
