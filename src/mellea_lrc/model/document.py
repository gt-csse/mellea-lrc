"""Native citation collections and replayable substage checkpoints."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Self

from pydantic import TypeAdapter, field_validator, model_validator

from mellea_lrc.model.citations import Citation, CitationVariant, FullCitationVariant, ShortCitationVariant
from mellea_lrc.model.citations.docket_root_review import SUBSTAGE as DOCKET_REASSIGNMENT
from mellea_lrc.model.citations.docket_root_review import DocketRootReview
from mellea_lrc.model.citations.full import FullCitation
from mellea_lrc.model.citations.full_docket import FullDocketCitation
from mellea_lrc.model.citations.history import latest
from mellea_lrc.model.citations.short import ShortCitation
from mellea_lrc.model.colocation import Colocation
from mellea_lrc.model.docket_locator_review import DocketLocatorReview
from mellea_lrc.model.execution import (
    DOCKET_LOCATOR_REVIEW_SUBSTAGE,
    GROW_ROOTS_RUNS,
    GROW_ROOTS_STAGES,
    CheckpointRun,
    grow_roots_runs,
)
from mellea_lrc.model.preprocessed_document import PreprocessedDocument
from mellea_lrc.model.reporter_content_validation import validate_reporter_content_reviews
from mellea_lrc.model.reporter_resolution_validation import validate_reporter_page_resolutions

_CITATION = TypeAdapter(CitationVariant)


class Document(PreprocessedDocument):
    """Source text, immutable citation histories, and ordered completion events."""

    citations: tuple[CitationVariant, ...] = ()
    runs: tuple[CheckpointRun, ...] = ()
    docket_locator_reviews: tuple[DocketLocatorReview, ...] = ()

    @classmethod
    def from_preprocessed(cls, source: PreprocessedDocument) -> Self:
        """Keep the exact source text, provenance, and component coordinates."""
        return cls.model_validate(source.model_dump(mode="python"))

    @property
    def substage_runs(self) -> tuple[str, ...]:
        """Completed atomic runs in their persisted event order."""
        return tuple(run.name for run in self.runs if run.kind == "substage")

    @property
    def stage_runs(self) -> tuple[str, ...]:
        """Completed stage boundaries in their persisted event order."""
        return tuple(run.name for run in self.runs if run.kind == "stage")

    @property
    def full_locators(self) -> tuple[FullCitationVariant, ...]:
        """Full reporter and docket occurrences in source order."""
        return tuple(citation for citation in self.citations if isinstance(citation, FullCitation))

    @property
    def short_citations(self) -> tuple[ShortCitationVariant, ...]:
        """Written short-form occurrences in source order."""
        return tuple(citation for citation in self.citations if isinstance(citation, ShortCitation))

    @property
    def roots(self) -> tuple[FullCitationVariant, ...]:
        """Full citations that currently represent their root groups."""
        return tuple(citation for citation in self.full_locators if latest(citation.root_id) == citation.id)

    @property
    def colocations(self) -> tuple[Colocation, ...]:
        """Derive current parsing groups from citation assignment histories."""
        groups: dict[str, list[str]] = {}
        for citation in self.full_locators:
            group_id = latest(citation.colocation_id)
            if group_id is not None:
                groups.setdefault(group_id, []).append(citation.id)
        return tuple(Colocation(id=group_id, citation_ids=tuple(ids)) for group_id, ids in groups.items())

    def _ensure_substage_open(self, substage: str) -> None:
        if substage in self.substage_runs:
            raise ValueError(f"Substage already completed: {substage}")

    def _pending_substages(self) -> set[str]:
        completed = set(self.substage_runs)
        pending = {
            node.substage
            for citation in self.citations
            for node in citation.nodes
            if node.substage not in completed
        }
        if self.docket_locator_reviews and DOCKET_LOCATOR_REVIEW_SUBSTAGE not in completed:
            pending.add(DOCKET_LOCATOR_REVIEW_SUBSTAGE)
        return pending

    def add_citation(self, citation: CitationVariant) -> Self:
        """Add one grounded occurrence in source order without changing this document."""
        citation = _CITATION.validate_python(citation.model_dump(mode="python"))
        if any(existing.id == citation.id for existing in self.citations):
            raise ValueError(f"Citation already exists: {citation.id}")
        for node in citation.nodes:
            self._ensure_substage_open(node.substage)
        return self._with_citation(citation)

    def replace_citation(self, citation: CitationVariant) -> Self:
        """Append decisions and readings while preserving the stored history exactly."""
        citation = _CITATION.validate_python(citation.model_dump(mode="python"))
        original = next((item for item in self.citations if item.id == citation.id), None)
        if original is None:
            raise KeyError(f"Unknown citation: {citation.id}")
        if type(original) is not type(citation):
            raise ValueError("Citation type cannot change")
        if citation.nodes[: len(original.nodes)] != original.nodes:
            raise ValueError("Citation nodes must be append-only")
        appended_nodes = citation.nodes[len(original.nodes) :]
        for node in appended_nodes:
            self._ensure_substage_open(node.substage)
        new_nodes = {node.id for node in appended_nodes}
        for name in type(citation).model_fields:
            if name in {"id", "kind", "nodes"}:
                continue
            prior = original._reading_entries(name)
            current = citation._reading_entries(name)
            if current[: len(prior)] != prior:
                raise ValueError(f"Citation {name} must be append-only")
            if any(reading.node_id not in new_nodes for reading in current[len(prior) :]):
                raise ValueError("New citation readings need a new decision node")
        return self._with_citation(citation)

    def _with_citation(self, citation: CitationVariant) -> Self:
        remaining = (item for item in self.citations if item.id != citation.id)
        ordered = tuple(sorted((*remaining, citation), key=lambda item: (item.site_span.start, item.id)))
        return type(self).model_validate({**self.model_dump(mode="python"), "citations": ordered})

    def complete_substage(self, substage: str) -> Self:
        """Commit an atomic boundary, including a run with no citation changes."""
        self._ensure_substage_open(substage)
        if self._pending_substages() - {substage}:
            raise ValueError("Complete the pending substage before starting another substage run")
        run = CheckpointRun(name=substage)
        return type(self).model_validate({**self.model_dump(mode="python"), "runs": (*self.runs, run)})

    def complete_stage(self, stage: str) -> Self:
        """Commit a stage after all its atomic checkpoints are complete."""
        if stage in self.stage_runs:
            raise ValueError(f"Stage already completed: {stage}")
        if self._pending_substages():
            raise ValueError("Complete the pending substage before completing a stage")
        run = CheckpointRun(kind="stage", name=stage)
        return type(self).model_validate({**self.model_dump(mode="python"), "runs": (*self.runs, run)})

    def get_substage(self, substage: str) -> Self:
        """Reconstruct exactly the document at a completed substage boundary."""
        return self._get_checkpoint("substage", substage)

    def get_stage(self, stage: str) -> Self:
        """Reconstruct exactly the document at a completed stage boundary."""
        return self._get_checkpoint("stage", stage)

    def _get_checkpoint(self, kind: str, name: str) -> Self:
        try:
            cutoff = next(
                index + 1 for index, run in enumerate(self.runs) if run.kind == kind and run.name == name
            )
        except StopIteration as exc:
            raise KeyError(f"{kind.capitalize()} has not run: {name}") from exc
        runs = self.runs[:cutoff]
        included = {run.name for run in runs if run.kind == "substage"}
        citations: list[CitationVariant] = []
        for citation in self.citations:
            count = 0
            for node in citation.nodes:
                if node.substage not in included:
                    break
                count += 1
            if count:
                citations.append(citation._through_node_count(count))
        return type(self).model_validate(
            {
                **self.model_dump(mode="python"),
                "citations": tuple(citations),
                "runs": runs,
                "docket_locator_reviews": (
                    self.docket_locator_reviews if DOCKET_LOCATOR_REVIEW_SUBSTAGE in included else ()
                ),
            }
        )

    @field_validator("citations", mode="before")
    @classmethod
    def _revalidate_citation_instances(cls, value: object) -> object:
        """Recheck nested histories even for copied or constructed citation instances."""
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray, Mapping)):
            return tuple(
                citation.model_dump(mode="python") if isinstance(citation, Citation) else citation
                for citation in value
            )
        return value

    @model_validator(mode="after")
    def _validate_citations(self) -> Self:
        ids = tuple(citation.id for citation in self.citations)
        if len(set(ids)) != len(ids):
            raise ValueError("Citation IDs must be unique")
        ordered = tuple(sorted(self.citations, key=lambda item: (item.site_span.start, item.id)))
        if self.citations != ordered:
            raise ValueError("Citations must be ordered by source position")
        for citation in self.citations:
            citation.validate_source(self.text)
        return self

    @model_validator(mode="after")
    def _validate_runs(self) -> Self:
        names = self.substage_runs
        if len(set(names)) != len(names):
            raise ValueError("Substage runs must be unique")
        if self.stage_runs:
            history = grow_roots_runs(self.runs)
            if history != GROW_ROOTS_RUNS[: len(history)]:
                raise ValueError("Stage runs must follow completed substages in grow_roots workflow order")
        pending = self._pending_substages()
        if len(pending) > 1:
            raise ValueError("Only one substage may have pending citation changes")
        positions = {name: index for index, name in enumerate(names)}
        for citation in self.citations:
            previous = -1
            for node in citation.nodes:
                position = positions.get(node.substage, len(names))
                if position < previous:
                    raise ValueError("Citation nodes cannot move backward across substage runs")
                previous = position
        return self

    @model_validator(mode="after")
    def _validate_docket_locator_reviews(self) -> Self:
        hunt = DOCKET_LOCATOR_REVIEW_SUBSTAGE
        ordered_rules = GROW_ROOTS_STAGES[0].substages
        if hunt in self.substage_runs:
            if self.substage_runs[:3] != (*ordered_rules, hunt):
                raise ValueError("Docket locator review must follow both rule locator steps")
        elif not self.docket_locator_reviews:
            return self
        elif self.substage_runs != ordered_rules or self.stage_runs:
            raise ValueError("Pending docket locator reviews must precede the discovery boundary")

        discovered = {}
        for citation in self.citations:
            if citation.nodes[0].substage != hunt:
                continue
            if not isinstance(citation, FullDocketCitation):
                raise ValueError("Docket locator review can discover only full docket citations")
            discovered[citation.id] = citation.locator[0]
        prior = tuple(
            citation.site_span for citation in self.citations if citation.nodes[0].substage in ordered_rules
        )
        accepted = set()
        previous_end = 0
        for review in self.docket_locator_reviews:
            review.validate_source(self.text)
            if review.locator_span.start < previous_end or any(
                review.locator_span.overlaps(span) for span in prior
            ):
                raise ValueError("Docket locator reviews must be ordered and avoid earlier locator spans")
            previous_end = review.locator_span.end
            if review.accepted:
                locator = discovered.get(review.citation_id)
                if locator is None or (locator.span, locator.number_span) != (
                    review.locator_span,
                    review.number_span,
                ):
                    raise ValueError("An accepted docket review must ground its discovered citation")
                accepted.add(review.citation_id)
        if accepted != discovered.keys():
            raise ValueError("Every model-discovered docket citation needs an accepted site review")
        return self

    @model_validator(mode="after")
    def _validate_reporter_page_resolutions(self) -> Self:
        validate_reporter_page_resolutions(self.citations, self.substage_runs)
        validate_reporter_content_reviews(self.citations)
        return self

    @model_validator(mode="after")
    def _validate_colocations(self) -> Self:
        """Every completed checkpoint must retain whole parsing groups."""
        positions = {name: index for index, name in enumerate(self.substage_runs)}
        for cutoff in range(len(self.substage_runs)):
            sizes: dict[str, int] = {}
            for citation in self.full_locators:
                node_positions = {
                    node.id: positions.get(node.substage, len(positions)) for node in citation.nodes
                }
                group_id = next(
                    (
                        update.value
                        for update in reversed(citation.colocation_id)
                        if node_positions[update.node_id] <= cutoff
                    ),
                    None,
                )
                if group_id is not None:
                    sizes[group_id] = sizes.get(group_id, 0) + 1
            if any(size < 2 for size in sizes.values()):
                raise ValueError("A colocation group needs at least two citations")
        return self

    @model_validator(mode="after")
    def _validate_roots(self) -> Self:
        """Every completed checkpoint must have direct links to roots."""
        updates: dict[str, dict[str, str | None]] = {}
        discoveries: dict[str, set[str]] = {}
        for citation in self.citations:
            if isinstance(citation, FullCitation):
                discoveries.setdefault(citation.nodes[0].substage, set()).add(citation.id)
            substages = {node.id: node.substage for node in citation.nodes}
            for update in citation.root_id:
                assignments = updates.setdefault(substages[update.node_id], {})
                assignments[citation.id] = update.value

        citation_ids = {citation.id for citation in self.full_locators}
        if any(
            root is not None and root not in citation_ids
            for assignments in updates.values()
            for root in assignments.values()
        ):
            raise ValueError("Citation attachment refers to an unknown root")

        roots: dict[str, str | None] = {}
        discovered: set[str] = set()
        grouped = False
        for substage in self.substage_runs:
            discovered.update(discoveries.get(substage, ()))
            assignments = updates.get(substage, {})
            if substage == DOCKET_REASSIGNMENT:
                if not grouped:
                    raise ValueError("Docket root review must follow root formation")
                self._validate_docket_reassignment(roots, assignments)
            roots.update(assignments)
            if any(root is not None and roots.get(root) != root for root in roots.values()):
                raise ValueError("Citation attachment must point to a self-root at each checkpoint")
            grouped = grouped or substage == "grow_roots.form_root_groups.form_roots"
            if grouped and any(roots.get(citation_id) is None for citation_id in discovered):
                raise ValueError("Each discovered citation must have a root after root formation")
        return self

    def _validate_docket_reassignment(
        self, roots: dict[str, str | None], assignments: dict[str, str | None]
    ) -> None:
        docket_positions: dict[str, int] = {}
        reviews: list[DocketRootReview] = []
        for index, citation in enumerate(self.full_locators):
            if isinstance(citation, FullDocketCitation):
                docket_positions[citation.id] = index
                if citation.docket_root_review is not None:
                    reviews.append(citation.docket_root_review)
        seen: set[str] = set()
        changes: dict[str, str] = {}
        for review in reviews:
            candidates = review.candidate_ids
            if any(
                identifier not in docket_positions or roots.get(identifier) != identifier
                for identifier in candidates
            ):
                raise ValueError("Docket root review candidates must be prior docket roots")
            if seen.intersection(candidates) or sorted(candidates, key=docket_positions.__getitem__) != list(
                candidates
            ):
                raise ValueError("Docket root review neighborhoods must be disjoint and in source order")
            seen.update(candidates)
            changes.update(review.root_changes())
        expected = {identifier: changes[root] for identifier, root in roots.items() if root in changes}
        if assignments != expected:
            raise ValueError("Docket reassignment must follow the saved partitions")
