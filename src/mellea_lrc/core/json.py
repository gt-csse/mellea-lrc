"""JSON conversion shared by native checkpoints and serialization artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import TypeAlias

JsonValue: TypeAlias = str | int | float | bool | list["JsonValue"] | dict[str, "JsonValue"] | None


def serialize_dataclass(value: object) -> dict[str, JsonValue]:
    """Serialize dataclass fields, omitting opt-in fields that are unset."""
    if not is_dataclass(value) or isinstance(value, type):
        msg = f"Expected a dataclass instance, got {type(value).__name__}"
        raise TypeError(msg)
    payload = {}
    for field in fields(value):
        item = getattr(value, field.name)
        if item is not None or not field.metadata.get("omit_when_none"):
            payload[field.name] = serialize_value(item)
    return payload


def serialize_value(value: object) -> JsonValue:
    """Convert supported immutable domain values into JSON-compatible values."""
    if isinstance(value, Enum):
        return serialize_value(value.value)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return serialize_dataclass(value)
    if isinstance(value, Mapping):
        return {str(key): serialize_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [serialize_value(item) for item in value]
    msg = f"Cannot serialize {type(value).__name__} as JSON"
    raise TypeError(msg)
