"""Full citation occurrences identified by a reporter locator."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import Field, model_validator

from mellea_lrc.model.citations.fields import FullReporterLocator
from mellea_lrc.model.citations.fields.base import NotStatedField
from mellea_lrc.model.citations.full import FullCitation
from mellea_lrc.model.citations.history import Node
from mellea_lrc.model.citations.judgments import (
    MatchResult,
    ReporterExactCaseNameJudgment,
    ReporterExactCourtJudgment,
    ReporterExactDateJudgment,
)
from mellea_lrc.model.citations.kind import FullCitationKind
from mellea_lrc.model.citations.reporter_lookup import (
    REPORTER_LOOKUP_CANDIDATE_LIMIT,
    ReporterExactAmbiguityOutcome,
    ReporterExactAmbiguityResolution,
    ReporterExactCandidateDocket,
    ReporterExactDocket,
    ReporterExactLookup,
    ReporterExactLookupOutcome,
    ReporterExactLookupQuery,
)
from mellea_lrc.model.citations.reporter_review import AMBIGUOUS_REVIEW, UNIQUE_REVIEW, ReporterModelReview
from mellea_lrc.model.span import Span


class FullReporterCitation(FullCitation):
    """A reporter occurrence with an exact locator and contextual field histories."""

    kind: Literal[FullCitationKind.REPORTER] = FullCitationKind.REPORTER
    locator: Annotated[tuple[FullReporterLocator, ...], Field(min_length=1)]
    reporter_exact_lookup: ReporterExactLookup | None = None
    reporter_exact_docket: ReporterExactDocket | None = None
    reporter_exact_candidate_dockets: tuple[ReporterExactCandidateDocket, ...] = ()

    reporter_exact_ambiguity_resolution: ReporterExactAmbiguityResolution | None = None
    reporter_model_review: ReporterModelReview | None = None
    case_name_judgments: tuple[ReporterExactCaseNameJudgment, ...] = ()
    court_judgments: tuple[ReporterExactCourtJudgment, ...] = ()
    date_judgments: tuple[ReporterExactDateJudgment, ...] = ()

    _same_node_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "reporter_exact_candidate_dockets",
            "case_name_judgments",
            "court_judgments",
            "date_judgments",
        }
    )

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

    def with_reporter_exact_ambiguity_resolution(self, result: ReporterExactAmbiguityResolution) -> Self:
        """Append one explicit rule-only selection result."""
        if self.reporter_exact_ambiguity_resolution is not None:
            raise ValueError("Reporter exact ambiguity is already resolved")
        if result.node_id != self._decision_node_id():
            raise ValueError("Ambiguity resolution must point to the current decision node")
        return self._with_log(reporter_exact_ambiguity_resolution=result)

    def with_reporter_model_review(self, result: ReporterModelReview) -> Self:
        """Save the review outcome under the current decision node."""
        if result.node_id != self._decision_node_id():
            raise ValueError("Reporter model review must point to the current decision node")
        if self.reporter_model_review is not None:
            raise ValueError("Reporter model review is already recorded")
        return self._with_log(reporter_model_review=result)

    def with_case_name_judgment(
        self, reading_index: int | None, candidate_index: int, result: MatchResult
    ) -> Self:
        judgment = ReporterExactCaseNameJudgment(
            node_id=self._decision_node_id(),
            reading_index=reading_index,
            candidate_index=candidate_index,
            result=result,
        )
        return self._with_log(case_name_judgments=(*self.case_name_judgments, judgment))

    def with_court_judgment(
        self, reading_index: int | None, candidate_index: int, result: MatchResult
    ) -> Self:
        judgment = ReporterExactCourtJudgment(
            node_id=self._decision_node_id(),
            reading_index=reading_index,
            candidate_index=candidate_index,
            result=result,
        )
        return self._with_log(court_judgments=(*self.court_judgments, judgment))

    def with_date_judgment(
        self, reading_index: int | None, candidate_index: int, result: MatchResult
    ) -> Self:
        judgment = ReporterExactDateJudgment(
            node_id=self._decision_node_id(),
            reading_index=reading_index,
            candidate_index=candidate_index,
            result=result,
        )
        return self._with_log(date_judgments=(*self.date_judgments, judgment))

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

    @model_validator(mode="after")
    def _validate_reporter_judgments(self) -> Self:
        if not any(
            (
                self.reporter_exact_ambiguity_resolution,
                self.case_name_judgments,
                self.court_judgments,
                self.date_judgments,
            )
        ):
            return self
        lookup = self.reporter_exact_lookup
        if lookup is None or lookup.response is None:
            raise ValueError("Reporter comparisons require a saved exact lookup response")
        positions = {node.id: index for index, node in enumerate(self.nodes)}
        candidates = lookup.response.clusters
        resolution = self.reporter_exact_ambiguity_resolution
        if resolution is not None:
            if lookup.outcome is not ReporterExactLookupOutcome.AMBIGUOUS:
                raise ValueError("Ambiguity resolution requires an ambiguous exact lookup")
            if any(index >= len(candidates) for index in resolution.passing_candidate_indices):
                raise ValueError("Ambiguity resolution points beyond the lookup candidates")
            if positions[lookup.node_id] >= positions[resolution.node_id]:
                raise ValueError("Ambiguity resolution must follow exact lookup")
            if (resolution.outcome is ReporterExactAmbiguityOutcome.CANDIDATE_LIMIT_EXCEEDED) != (
                len(candidates) >= REPORTER_LOOKUP_CANDIDATE_LIMIT
            ):
                raise ValueError("Large candidate deferral must match the lookup candidate count")

        for judgments, readings in (
            (self.case_name_judgments, self.case_name),
            (self.court_judgments, self.court),
            (self.date_judgments, self.date),
        ):
            if len({(item.node_id, item.candidate_index) for item in judgments}) != len(judgments):
                raise ValueError("Reporter field judgments must have distinct candidates within a node")
            for judgment in judgments:
                position = positions[judgment.node_id]
                if judgment.candidate_index >= len(candidates):
                    raise ValueError("Judgment points beyond the reporter lookup candidates")
                if positions[lookup.node_id] >= position:
                    raise ValueError("Reporter judgments must follow exact lookup")

                reading_index = judgment.reading_index
                if reading_index is None:
                    if any(positions[reading.node_id] <= position for reading in readings):
                        raise ValueError("Judgment must point to an available field reading")
                    continue
                if reading_index >= len(readings):
                    raise ValueError("Judgment points beyond its field-reading log")
                reading = readings[reading_index]
                if positions[reading.node_id] > position:
                    raise ValueError("Judgment cannot assess a later field reading")
                if isinstance(reading, NotStatedField) and judgment.result is not MatchResult.UNAVAILABLE:
                    raise ValueError("A not-stated field reading is unavailable for comparison")
        return self

    @model_validator(mode="after")
    def _validate_reporter_model_review(self) -> Self:
        review = self.reporter_model_review
        if review is None:
            return self
        lookup = self.reporter_exact_lookup
        if lookup is None or lookup.response is None:
            raise ValueError("Reporter model review requires a saved lookup response")
        nodes = {node.id: (index, node.substage) for index, node in enumerate(self.nodes)}
        position, substage = nodes[review.node_id]
        if nodes[lookup.node_id][0] >= position:
            raise ValueError("Reporter model review must follow its lookup response")
        choice = review.decision.selected_candidate_index if review.decision is not None else None
        if choice is not None and choice >= len(lookup.response.clusters):
            raise ValueError("Reporter model review selected an unavailable lookup candidate")
        if any(nodes[item.node_id][0] < position for item in self.identity_judgments):
            raise ValueError("Reporter model review requires an unresolved root")
        if substage == UNIQUE_REVIEW and lookup.outcome is ReporterExactLookupOutcome.UNIQUE:
            if review.decision is not None and choice != 0:
                raise ValueError("Unique reporter review must assess the sole lookup candidate")
        elif substage == AMBIGUOUS_REVIEW and lookup.outcome is ReporterExactLookupOutcome.AMBIGUOUS:
            resolution = self.reporter_exact_ambiguity_resolution
            if (
                resolution is None
                or resolution.outcome is not ReporterExactAmbiguityOutcome.NO_UNIQUE_RULE_MATCH
                or nodes[resolution.node_id][0] >= position
            ):
                raise ValueError("Ambiguous reporter model review requires prior unresolved rule review")
        else:
            raise ValueError("Reporter model review must use its lookup outcome's review substage")

        materialized = {
            field: tuple(item for item in log if item.node_id == review.node_id)
            for field, log in (
                ("case_name", self.case_name_judgments),
                ("court", self.court_judgments),
                ("date", self.date_judgments),
            )
        }
        if review.decision is None or choice is None:
            if any(materialized.values()) or any(
                item.node_id == review.node_id for item in self.identity_judgments
            ):
                raise ValueError("A reporter review without a selected candidate cannot make judgments")
            return self
        for field, judgments in materialized.items():
            expected = getattr(review.decision, field).result
            if (
                len(judgments) != 1
                or judgments[0].candidate_index != choice
                or judgments[0].result is not expected
            ):
                raise ValueError("Reporter field judgments must agree with the saved model review")
        return self
