"""Exact Id./Ibid. and named supra locator readings."""

from __future__ import annotations

import re
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from mellea_lrc.model.citations.fields.base import CitationField, normalization_record, source_quote
from mellea_lrc.model.span import Span
from mellea_lrc.parsing.markers import ID_MARKER
from mellea_lrc.parsing.supra import supra_readings


class IdValue(BaseModel):
    """The written Id. or Ibid. marker, independent of its antecedent."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    keyword: Literal["id", "ibid"]


class SupraValue(BaseModel):
    """The name fragment and optional volume written before supra."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    antecedent: str
    volume: int | None


def _normalize_id(quote: str) -> IdValue:
    if (match := re.match(ID_MARKER, quote, re.I)) is None:
        raise ValueError("Id citation has no supported Id. or Ibid. marker")
    return IdValue(keyword="ibid" if match[1].lower().startswith("ibid") else "id")


def _normalize_supra(quote: str) -> SupraValue:
    readings = supra_readings(quote)
    if len(readings) != 1 or readings[0].span != (0, len(quote)):
        raise ValueError("Supra quote must be one complete named supra reference")
    reading = readings[0]
    name = quote[slice(*reading.antecedent_span)]
    return SupraValue(antecedent=" ".join(name.split()), volume=reading.volume)


class IdField(CitationField[IdValue]):
    quote: str
    span: Span

    @classmethod
    def from_source(cls, source: str, span: Span, *, node_id: str) -> Self:
        quote = source_quote(source, span)
        return cls(
            node_id=node_id, quote=quote, span=span, **normalization_record(lambda: _normalize_id(quote))
        )

    @model_validator(mode="after")
    def _validate_normalization(self) -> Self:
        self.validate_normalization(lambda: _normalize_id(self.quote))
        return self


class SupraField(CitationField[SupraValue]):
    quote: str
    span: Span

    @classmethod
    def from_source(cls, source: str, span: Span, *, node_id: str) -> Self:
        quote = source_quote(source, span)
        return cls(
            node_id=node_id, quote=quote, span=span, **normalization_record(lambda: _normalize_supra(quote))
        )

    @model_validator(mode="after")
    def _validate_normalization(self) -> Self:
        self.validate_normalization(lambda: _normalize_supra(self.quote))
        return self
