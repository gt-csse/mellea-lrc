"""Recover filing quotes and verify their structured case-name parts."""

from __future__ import annotations

import re

from mellea_lrc.matching.literal_to_regex import fuzzy_literal
from mellea_lrc.model.citations.fields.case_name import CaseName


def quote_matches(quote: str, window: str) -> list[re.Match[str]]:
    clean = quote.strip()
    if not clean:
        return []
    start = r"(?<!\w)" if clean[0].isalnum() else ""
    end = r"(?!\w)" if clean[-1].isalnum() else ""
    literal = list(re.finditer(start + re.escape(clean) + end, window))
    if literal:
        return literal
    return list(re.finditer(start + fuzzy_literal(clean, whitespace=True, newline=True) + end, window))


def validate_name_normalization(quote: str | None, normalized: CaseName | None) -> None:
    if quote is None:
        if normalized is not None:
            raise ValueError("Case-name normalization requires a grounded filing reading")
        return
    if normalized is None:
        raise ValueError("The case name has a filing reading; supply its structured normalization")
    try:
        written = CaseName.from_quote(quote)
    except ValueError as exc:
        raise ValueError("The proposed case-name quote does not support its structured form") from exc
    if normalized.kind is not written.kind or any(
        not quote_matches(part, getattr(written, field) or "")
        for field in ("plaintiff", "defendant", "subject", "partial")
        if (part := getattr(normalized, field)) is not None
    ):
        raise ValueError("Normalize only case-name parts supported by the filing quote")
