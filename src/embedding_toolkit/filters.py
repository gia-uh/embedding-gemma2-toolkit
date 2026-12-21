"""Composable, JSON-serializable metadata filters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .errors import InvalidRequestError


class Filter:
    """Base predicate; supports ``&``, ``|`` and ``~`` composition."""

    def matches(
        self, record: Mapping[str, Any]
    ) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError

    def __and__(self, other: "Filter") -> "Filter":
        return AndFilter((self, _ensure_filter(other)))

    def __or__(self, other: "Filter") -> "Filter":
        return OrFilter((self, _ensure_filter(other)))

    def __invert__(self) -> "Filter":
        return NotFilter(self)


def _lookup(record: Mapping[str, Any], name: str) -> tuple[bool, Any]:
    if name in record:
        return True, record[name]
    current: Any = record
    for part in name.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return False, None
    return True, current


@dataclass(frozen=True)
class FieldFilter(Filter):
    field: str
    op: str
    value: Any = None

    def matches(self, record: Mapping[str, Any]) -> bool:
        found, actual = _lookup(record, self.field)
        if self.op == "exists":
            return found if self.value else not found
        if not found:
            return self.op == "ne"
        try:
            if self.op == "eq":
                return actual == self.value
            if self.op == "ne":
                return actual != self.value
            if self.op == "gt":
                return actual > self.value
            if self.op == "gte":
                return actual >= self.value
            if self.op == "lt":
                return actual < self.value
            if self.op == "lte":
                return actual <= self.value
            if self.op == "in":
                return actual in self.value
            if self.op == "contains":
                return self.value in actual
            if self.op == "startswith":
                return isinstance(actual, str) and actual.startswith(str(self.value))
            if self.op == "endswith":
                return isinstance(actual, str) and actual.endswith(str(self.value))
        except TypeError:
            return False
        raise InvalidRequestError(f"unknown filter operator {self.op!r}")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": self.op, "field": self.field}
        if self.op == "exists":
            payload["value"] = bool(self.value)
        else:
            payload["value"] = self.value
        return payload


@dataclass(frozen=True)
class AndFilter(Filter):
    filters: tuple[Filter, ...]

    def matches(self, record: Mapping[str, Any]) -> bool:
        return all(item.matches(record) for item in self.filters)

    def to_dict(self) -> dict[str, Any]:
        return {"op": "and", "filters": [item.to_dict() for item in self.filters]}


@dataclass(frozen=True)
class OrFilter(Filter):
    filters: tuple[Filter, ...]

    def matches(self, record: Mapping[str, Any]) -> bool:
        return any(item.matches(record) for item in self.filters)

    def to_dict(self) -> dict[str, Any]:
        return {"op": "or", "filters": [item.to_dict() for item in self.filters]}


@dataclass(frozen=True)
class NotFilter(Filter):
    filter: Filter

    def matches(self, record: Mapping[str, Any]) -> bool:
        return not self.filter.matches(record)

    def to_dict(self) -> dict[str, Any]:
        return {"op": "not", "filter": self.filter.to_dict()}


class Field:
    """Field accessor producing :class:`FieldFilter` objects."""

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise InvalidRequestError("filter field name must be a non-empty string")
        self.name = name

    def eq(self, value: Any) -> FieldFilter:
        return FieldFilter(self.name, "eq", value)

    def ne(self, value: Any) -> FieldFilter:
        return FieldFilter(self.name, "ne", value)

    def gt(self, value: Any) -> FieldFilter:
        return FieldFilter(self.name, "gt", value)

    def gte(self, value: Any) -> FieldFilter:
        return FieldFilter(self.name, "gte", value)

    def lt(self, value: Any) -> FieldFilter:
        return FieldFilter(self.name, "lt", value)

    def lte(self, value: Any) -> FieldFilter:
        return FieldFilter(self.name, "lte", value)

    def in_(self, values: Sequence[Any]) -> FieldFilter:
        return FieldFilter(self.name, "in", list(values))

    def contains(self, value: Any) -> FieldFilter:
        return FieldFilter(self.name, "contains", value)

    def startswith(self, value: str) -> FieldFilter:
        return FieldFilter(self.name, "startswith", value)

    def endswith(self, value: str) -> FieldFilter:
        return FieldFilter(self.name, "endswith", value)

    def exists(self) -> FieldFilter:
        return FieldFilter(self.name, "exists", True)

    def missing(self) -> FieldFilter:
        return FieldFilter(self.name, "exists", False)


def field(name: str) -> Field:
    return Field(name)


def _ensure_filter(value: Any) -> Filter:
    if isinstance(value, Filter):
        return value
    raise InvalidRequestError(f"expected a Filter, got {type(value).__name__}")


def parse_filter(data: Mapping[str, Any]) -> Filter:
    """Rebuild a filter from its JSON dictionary representation."""
    if not isinstance(data, Mapping):
        raise InvalidRequestError("filter specification must be an object")
    op = data.get("op")
    if op in ("and", "or"):
        items = data.get("filters")
        if not isinstance(items, list) or not items:
            raise InvalidRequestError(f"filter {op!r} needs a non-empty 'filters' list")
        parsed = tuple(parse_filter(item) for item in items)
        return AndFilter(parsed) if op == "and" else OrFilter(parsed)
    if op == "not":
        inner = data.get("filter")
        if not isinstance(inner, Mapping):
            raise InvalidRequestError("filter 'not' needs a 'filter' object")
        return NotFilter(parse_filter(inner))
    if "field" not in data:
        raise InvalidRequestError("leaf filter needs a 'field'")
    name = str(data["field"])
    if op == "exists":
        return FieldFilter(name, "exists", bool(data.get("value", True)))
    if op in (
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte",
        "in",
        "contains",
        "startswith",
        "endswith",
    ):
        return FieldFilter(name, str(op), data.get("value"))
    raise InvalidRequestError(f"unknown filter op {op!r}")


__all__ = [
    "AndFilter",
    "Field",
    "FieldFilter",
    "Filter",
    "NotFilter",
    "OrFilter",
    "field",
    "parse_filter",
]
