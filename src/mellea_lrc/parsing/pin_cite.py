"""Pinpoint grammar shared by typed citation-field normalization."""

import re

# PDF text may insert horizontal space around range separators. Newlines
# within a range are not normalized into a continuous written target.
PIN_RANGE_JOIN = r"[^\S\r\n]*[-–][^\S\r\n]*"
_HSPACE = r"[^\S\r\n]"

# The settled reader's whitespace-relaxed literal "at " is exactly this
# pattern. Keep the field grammar independent of extraction or workflows.
_AT = r"at\s*"
_LABEL = r"\*|¶{1,2}"
_NOTE_START = rf"{_HSPACE}+(?:(?:&|and){_HSPACE}*)?(?:n{{1,2}}\.|fn\.?){_HSPACE}*"
_NUMBER = rf"(?:{_LABEL})?{_HSPACE}*\d+(?:{PIN_RANGE_JOIN}\d+)?"
_ITEM = rf"{_NUMBER}(?:{_NOTE_START}\d+(?:{PIN_RANGE_JOIN}\d+)?)?"
AT_PREFIX = re.compile(_AT, re.I)
PIN_PREFIX = re.compile(rf"^\s*,?\s*(?:{_AT})?(?P<pin>{_ITEM}(?:,\s*{_ITEM})*)", re.I)
PIN_PART = re.compile(
    rf"(?P<label>{_LABEL})?{_HSPACE}*(?P<first>\d+)"
    rf"(?:{PIN_RANGE_JOIN}(?P<last>\d+))?"
    rf"(?:{_NOTE_START}(?P<footnote>\d+(?:{PIN_RANGE_JOIN}\d+)?))?\Z",
    re.I,
)
_REFERENCE_PIN_JOIN = re.compile(rf"\s*(?:,\s*)*(?:{_AT}|(?=[*¶]))", re.I)


def pin_after(source: str, start: int, end: int) -> tuple[int, int] | None:
    """Return the exact offsets of an immediately adjacent written pinpoint."""
    if match := PIN_PREFIX.match(source[start:end]):
        return start + match.start("pin"), start + match.end("pin")
    return None


def reference_pin_after(source: str, start: int, end: int) -> tuple[int, int] | None:
    """Read a pinpoint with an explicit at, star-page, or paragraph marker."""
    if marker := _REFERENCE_PIN_JOIN.match(source, start, end):
        return pin_after(source, marker.end(), end)
    return None
