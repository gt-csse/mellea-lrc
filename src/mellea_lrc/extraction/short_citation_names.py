"""Read and compare case names written beside short-form citation locators."""

import re

from mellea_lrc.matching.literal_to_regex import fuzzy_literal
from mellea_lrc.model.span import Span

_NAME_PREFIX = re.compile(r"(?P<name>[A-Z][\w.'’&/-]*(?:\s+[\w.'’&/-]+){0,12})\s*[,(]\s*$")
_SIGNAL = re.compile(r"(?:See(?:\s+also)?|But\s+see|Cf\.|Accord|Compare)\s+", re.I)


def name_pattern(name: str) -> str:
    """Match a complete literal name or party fragment with flexible whitespace."""
    return rf"(?<!\w){fuzzy_literal(name, whitespace=True, newline=True)}(?!\w)"


def named_roots(name: str, names: dict[str, set[str]]) -> set[str]:
    expression = re.compile(name_pattern(name), re.I)
    return {root for alias, roots in names.items() if expression.search(alias) for root in roots}


def adjacent_name(prefix: str, offset: int, names: dict[str, set[str]]) -> Span | None:
    """Read a name only when a comma or parenthesis joins it to the locator."""
    known = [
        match for alias in names if (match := re.search(rf"({name_pattern(alias)})\s*[,(]\s*$", prefix, re.I))
    ]
    if known:
        start, end = min(known, key=lambda match: match.start()).span(1)
        return Span(offset + start, offset + end)
    if match := _NAME_PREFIX.search(prefix):
        start, end = match.span("name")
        if signal := _SIGNAL.match(prefix, start, end):
            start = signal.end()
        if start < end:
            return Span(offset + start, offset + end)
    return None
