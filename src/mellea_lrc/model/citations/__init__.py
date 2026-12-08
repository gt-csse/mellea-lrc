"""Native citations, typed field histories, and local decision nodes."""

from typing import Annotated, TypeAlias

from pydantic import Field

from mellea_lrc.model.citations.citation import Citation
from mellea_lrc.model.citations.full import FullCitation
from mellea_lrc.model.citations.full_docket import FullDocketCitation
from mellea_lrc.model.citations.full_reporter import FullReporterCitation
from mellea_lrc.model.citations.history import Node, RelationshipUpdate, latest
from mellea_lrc.model.citations.kind import FullCitationKind, ShortCitationKind
from mellea_lrc.model.citations.short import (
    IdCitation,
    ReferenceCitation,
    ShortReporterCitation,
    SupraCitation,
)

FullCitationVariant: TypeAlias = Annotated[
    FullReporterCitation | FullDocketCitation,
    Field(discriminator="kind"),
]
ShortCitationVariant: TypeAlias = Annotated[
    IdCitation | ReferenceCitation | ShortReporterCitation | SupraCitation,
    Field(discriminator="kind"),
]
CitationVariant: TypeAlias = Annotated[
    FullReporterCitation
    | FullDocketCitation
    | IdCitation
    | ReferenceCitation
    | ShortReporterCitation
    | SupraCitation,
    Field(discriminator="kind"),
]

__all__ = [
    "Citation",
    "CitationVariant",
    "FullCitation",
    "FullCitationKind",
    "FullCitationVariant",
    "FullDocketCitation",
    "FullReporterCitation",
    "IdCitation",
    "Node",
    "ReferenceCitation",
    "RelationshipUpdate",
    "ShortCitationKind",
    "ShortCitationVariant",
    "ShortReporterCitation",
    "SupraCitation",
    "latest",
]
