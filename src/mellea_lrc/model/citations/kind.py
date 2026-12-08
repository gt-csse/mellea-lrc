"""Kinds of native citation occurrences."""

from enum import Enum


class FullCitationKind(str, Enum):
    REPORTER = "reporter"
    DOCKET = "docket"


class ShortCitationKind(str, Enum):
    REPORTER = "short_reporter"
    ID = "id"
    SUPRA = "supra"
    REFERENCE = "reference"
