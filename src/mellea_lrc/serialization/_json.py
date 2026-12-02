"""JSON field readers for serialization artifacts."""

from __future__ import annotations

from collections.abc import Mapping

from mellea_lrc.core.json import JsonValue as JsonValue
from mellea_lrc.core.json import serialize_dataclass as serialize_dataclass
from mellea_lrc.core.json import serialize_value as serialize_value


def require_mapping(value: object, *, name: str) -> Mapping[str, object]:
    """Return a JSON object or raise a useful decoding error."""
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        msg = f"{name} must be a JSON object"
        raise ValueError(msg)
    return value


def require_list(value: object, *, name: str) -> list[object]:
    """Return a JSON array or raise a useful decoding error."""
    if not isinstance(value, list):
        msg = f"{name} must be a JSON array"
        raise ValueError(msg)
    return value
