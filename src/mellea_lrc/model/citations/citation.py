"""Immutable citation occurrences with local decisions and typed field histories."""

from __future__ import annotations

from typing import Annotated, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mellea_lrc.model.citations.citation_content import (
    CONTENT_EVIDENCE,
    PROPOSITION_READING,
    ReporterCitationContentEvidence,
    ReporterCitationProposition,
    classify_content_evidence,
    confirmed_pages,
)
from mellea_lrc.model.citations.fields import (
    CaseName,
    CaseNameField,
    CaseNameKind,
    PinCiteField,
    PinCiteValue,
)
from mellea_lrc.model.citations.fields.base import CitationField, NotStatedField, current_reading
from mellea_lrc.model.citations.history import Node
from mellea_lrc.model.citations.ml_field_reading import MLFieldPrediction, MLFieldReading
from mellea_lrc.model.citations.reporter_page_resolution import ReporterCitationPageResolution
from mellea_lrc.model.span import Span


class Citation(BaseModel):
    """An immutable occurrence whose readings point to its decision nodes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    _creation_fields: ClassVar[frozenset[str]] = frozenset({"locator"})
    _same_node_fields: ClassVar[frozenset[str]] = frozenset()

    id: str = Field(min_length=1, pattern=r"\S")
    kind: str
    nodes: tuple[Node, ...]
    reporter_propositions: tuple[ReporterCitationProposition, ...] = ()
    reporter_content_evidence: tuple[ReporterCitationContentEvidence, ...] = ()
    case_name: tuple[CaseNameField | NotStatedField, ...] = ()
    pin_cite: Annotated[tuple[PinCiteField | NotStatedField, ...], Field(min_length=1)] | None = None
    ml_field_reading: MLFieldReading | None = None
    reporter_page_resolutions: tuple[ReporterCitationPageResolution, ...] = ()

    @property
    def site_span(self) -> Span:
        """The written source site used to order citation occurrences."""
        raise NotImplementedError

    def record(self, substage: str) -> Self:
        """Append a decision node that named field updates can share."""
        node = Node(id=f"{self.id}:node:{len(self.nodes)}", substage=substage)
        return self._with_log(nodes=(*self.nodes, node))

    def _decision_node_id(self) -> str:
        if len(self.nodes) < 2:
            raise ValueError("Record a decision node before changing citation fields")
        return self.nodes[-1].id

    def _with_log(self, **logs: object) -> Self:
        """Revalidate every immutable update, including ownership and ordering."""
        return type(self).model_validate({**self.model_dump(mode="python"), **logs})

    def _reading_entries(self, name: str):
        """Iterate a field's node-bound entries regardless of stored cardinality."""
        value = getattr(self, name)
        if value is None or isinstance(value, tuple):
            return value or ()
        return (value,)

    def _through_node_count(self, count: int) -> Self:
        """Recover the citation and its readings through a decision boundary."""
        if not 1 <= count <= len(self.nodes):
            raise ValueError("Citation cutoff must retain its creation node")
        nodes = self.nodes[:count]
        node_ids = {node.id for node in nodes}
        data = {**self.model_dump(mode="python"), "nodes": nodes}
        for name, field in type(self).model_fields.items():
            if name in {"id", "kind", "nodes"}:
                continue
            retained = tuple(
                reading for reading in self._reading_entries(name) if reading.node_id in node_ids
            )
            if not retained:
                data[name] = field.get_default()
            elif isinstance(getattr(self, name), tuple):
                data[name] = retained
            else:
                data[name] = retained[0]
        return type(self).model_validate(data)

    def with_reporter_page_resolution(self, result: ReporterCitationPageResolution) -> Self:
        """Append the page resolution under its current decision node."""
        if result.node_id != self._decision_node_id():
            raise ValueError("Page resolution must point to its decision node")
        return self._with_log(reporter_page_resolutions=(*self.reporter_page_resolutions, result))

    def with_reporter_proposition(self, result: ReporterCitationProposition) -> Self:
        if result.node_id != self._decision_node_id():
            raise ValueError("Proposition must belong to the current decision node")
        return self._with_log(reporter_propositions=(*self.reporter_propositions, result))

    def with_reporter_content_evidence(self, result: ReporterCitationContentEvidence) -> Self:
        if result.node_id != self._decision_node_id():
            raise ValueError("Content evidence must belong to the current decision node")
        return self._with_log(reporter_content_evidence=(*self.reporter_content_evidence, result))

    def with_ml_field_reading(self, result: MLFieldReading) -> Self:
        """Save raw model spans under the current decision node."""
        if result.node_id != self._decision_node_id():
            raise ValueError("ML field reading must point to the current decision node")
        if self.ml_field_reading is not None:
            raise ValueError("ML field reading is already recorded")
        return self._with_log(ml_field_reading=result)

    def get_ml_field_prediction(self) -> MLFieldPrediction:
        """Return the saved model prediction for this occurrence."""
        if self.ml_field_reading is None:
            raise ValueError("ML field prediction is unavailable")
        return self.ml_field_reading.prediction

    def with_case_name(self, source: str, span: Span, *, normalized: CaseName | None = None) -> Self:
        """Append an exact source quote with deterministic or model normalization."""
        reading = (
            CaseNameField.from_source(source, span, node_id=self._decision_node_id())
            if normalized is None
            else CaseNameField.from_model(source, span, normalized, node_id=self._decision_node_id())
        )
        return self._with_log(case_name=(*self.case_name, reading))

    def with_case_name_not_stated(self) -> Self:
        """Append absence without removing a previously quoted name."""
        reading = NotStatedField(node_id=self._decision_node_id())
        return self._with_log(case_name=(*self.case_name, reading))

    def get_case_name(self) -> CaseName:
        """Read the current name or its explicit unstated form."""
        reading = current_reading(self.case_name)
        return CaseName(kind=CaseNameKind.NOT_STATED) if reading is None else reading.get_normalized()

    def with_pin_cite(self, source: str, span: Span) -> Self:
        """Append a grounded pinpoint using the existing typed normalizer."""
        reading = PinCiteField.from_source(source, span, node_id=self._decision_node_id())
        return self._with_log(pin_cite=(*(self.pin_cite or ()), reading))

    def with_pin_cite_not_stated(self) -> Self:
        """Append absence without removing earlier pinpoint readings."""
        reading = NotStatedField(node_id=self._decision_node_id())
        return self._with_log(pin_cite=(*(self.pin_cite or ()), reading))

    def get_pin_cite(self) -> PinCiteValue | None:
        """Read current targets; an unnormalizable quoted pinpoint raises."""
        reading = current_reading(self.pin_cite)
        return None if reading is None else reading.get_normalized()

    def validate_source(self, source: str) -> None:
        """Check every historical quote against the owning source after loading."""
        for proposition in self.reporter_propositions:
            proposition.validate_source(source, self.site_span)
        for name in type(self).model_fields:
            if name in {"id", "kind", "nodes"}:
                continue
            for reading in self._reading_entries(name):
                if isinstance(reading, CitationField):
                    reading.validate_source(source)
                elif isinstance(reading, MLFieldReading):
                    reading.prediction.validate_source(source, self.site_span)

    @model_validator(mode="after")
    def _validate_history(self) -> Self:
        if not self.nodes:
            raise ValueError("Citation must have a creation node")
        positions = {node.id: index for index, node in enumerate(self.nodes)}
        if len(positions) != len(self.nodes):
            raise ValueError("Duplicate citation node")
        for index, node in enumerate(self.nodes):
            if node.id != f"{self.id}:node:{index}":
                raise ValueError("Decision node ID must belong to its citation and position")
        for name in type(self).model_fields:
            if name in {"id", "kind", "nodes"}:
                continue
            previous = -1
            for reading in self._reading_entries(name):
                position = positions.get(reading.node_id)
                if position is None:
                    raise ValueError(f"{name} refers to a missing node")
                if position < previous or (position == previous and name not in self._same_node_fields):
                    raise ValueError(f"{name} updates are out of order")
                if position == 0 and name not in self._creation_fields:
                    raise ValueError(f"{name} requires a later decision node")
                previous = position
        return self

    @model_validator(mode="after")
    def _validate_content_evidence(self) -> Self:
        if not self.reporter_propositions and not self.reporter_content_evidence:
            return self
        nodes = {node.id: (index, node.substage) for index, node in enumerate(self.nodes)}
        propositions: dict[int, tuple[int, int, ReporterCitationProposition]] = {}
        for index, proposition in enumerate(self.reporter_propositions):
            position, substage = nodes[proposition.node_id]
            resolution_index = proposition.resolution_index
            if (
                substage != PROPOSITION_READING
                or resolution_index >= len(self.reporter_page_resolutions)
                or nodes[self.reporter_page_resolutions[resolution_index].node_id][0] >= position
                or resolution_index in propositions
            ):
                raise ValueError("Each proposition must follow its own earlier page resolution")
            propositions[resolution_index] = (index, position, proposition)
        for evidence in self.reporter_content_evidence:
            position, substage = nodes[evidence.node_id]
            if substage != CONTENT_EVIDENCE or evidence.resolution_index >= len(
                self.reporter_page_resolutions
            ):
                raise ValueError("Content evidence must point to a page resolution")
            resolution = self.reporter_page_resolutions[evidence.resolution_index]
            if nodes[resolution.node_id][0] >= position or resolution.root_id != evidence.root_id:
                raise ValueError("Content evidence must follow its own resolved reporter root")
            index, proposition_position, proposition = propositions.get(
                evidence.resolution_index, (None, None, None)
            )
            if evidence.proposition_index != index or (
                proposition_position is not None and proposition_position >= position
            ):
                raise ValueError("Content evidence must reference its matching earlier proposition")
            if evidence.pages != confirmed_pages(
                resolution
            ) or evidence.outcome is not classify_content_evidence(resolution, proposition):
                raise ValueError("Content evidence must reflect its saved proposition and page candidates")
        return self
