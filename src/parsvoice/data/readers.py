"""JSONL and Parquet readers with schema and corruption reports.

A bad JSONL line is reported and does not discard the valid lines around it.
Parquet schema inspection lists column names and Arrow type strings without
requiring the caller to know the upstream dataset layout.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


@dataclass(frozen=True)
class RowReadError:
    """One unreadable record."""

    location: str
    message: str


@dataclass(frozen=True)
class ColumnSummary:
    """Types observed for one field."""

    name: str
    type_names: tuple[str, ...]
    present_count: int
    null_count: int


def read_jsonl(path: str | Path) -> tuple[list[dict[str, object]], tuple[RowReadError, ...]]:
    """Read a JSONL file. Blank lines are ignored."""
    rows: list[dict[str, object]] = []
    errors: list[RowReadError] = []
    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(RowReadError(f"line {line_number}", str(exc)))
                continue
            if not isinstance(value, dict):
                errors.append(RowReadError(f"line {line_number}", "JSONL row must be an object."))
                continue
            rows.append(value)
    return rows, tuple(errors)


def write_jsonl(path: str | Path, rows: list[dict[str, object]]) -> None:
    """Write records as UTF-8 JSONL."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def inspect_rows(rows: list[dict[str, object]]) -> tuple[ColumnSummary, ...]:
    """Summarize field names and Python types across records."""
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for name in row:
            if name not in seen:
                seen.add(name)
                names.append(name)
    summaries: list[ColumnSummary] = []
    for name in names:
        type_names: list[str] = []
        present = 0
        nulls = 0
        for row in rows:
            if name not in row or row[name] is None:
                nulls += 1
                continue
            present += 1
            type_name = type(row[name]).__name__
            if type_name not in type_names:
                type_names.append(type_name)
        summaries.append(
            ColumnSummary(
                name=name,
                type_names=tuple(type_names),
                present_count=present,
                null_count=nulls,
            )
        )
    return tuple(summaries)


def write_parquet(path: str | Path, rows: list[dict[str, object]]) -> None:
    """Write a small table. Nested values are stored as JSON strings."""
    if not rows:
        raise ValueError("Cannot write an empty Parquet table without a schema.")
    columns: dict[str, list[object]] = {name: [] for name in rows[0]}
    for row in rows:
        if set(row) != set(columns):
            raise ValueError("Parquet writer expects the same keys on every row.")
        for name in columns:
            value = row[name]
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            columns[name].append(value)
    table = pa.table(columns)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, destination)


def read_parquet_rows(path: str | Path) -> list[dict[str, object]]:
    """Read a Parquet file into row dictionaries."""
    table = pq.read_table(path)
    return table.to_pylist()


def parquet_schema(path: str | Path) -> tuple[tuple[str, str], ...]:
    """Return ``(column name, Arrow type string)`` pairs."""
    schema = pq.read_schema(path)
    return tuple((field.name, str(field.type)) for field in schema)


def read_table_or_error(path: str | Path) -> tuple[list[dict[str, object]], RowReadError | None]:
    """Read Parquet, converting a corrupt file into a row error."""
    try:
        return read_parquet_rows(path), None
    except (OSError, pa.ArrowInvalid, pa.ArrowException) as exc:
        return [], RowReadError(str(path), str(exc))
