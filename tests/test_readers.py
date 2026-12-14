"""Tests for JSONL, Parquet, and schema inspection."""

from parsvoice.data.readers import (
    inspect_rows,
    parquet_schema,
    read_jsonl,
    read_table_or_error,
    write_jsonl,
    write_parquet,
)


def test_jsonl_reports_a_corrupt_line_and_keeps_the_valid_rows(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id": "a", "text": "سلام"}\nnot-json\n{"id": "b"}\n', encoding="utf-8")
    rows, errors = read_jsonl(path)
    assert [row["id"] for row in rows] == ["a", "b"]
    assert len(errors) == 1
    assert errors[0].location == "line 2"
    summary = inspect_rows(rows)
    names = {column.name: column for column in summary}
    assert names["text"].present_count == 1
    assert names["text"].null_count == 1


def test_parquet_round_trip_and_corrupt_file(tmp_path) -> None:
    path = tmp_path / "rows.parquet"
    write_parquet(path, [{"id": "a", "duration": 1.5}, {"id": "b", "duration": 2.0}])
    schema = dict(parquet_schema(path))
    assert "id" in schema
    assert "duration" in schema
    rows, error = read_table_or_error(path)
    assert error is None
    assert rows[0]["id"] == "a"
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"this is not parquet")
    recovered, failure = read_table_or_error(broken)
    assert recovered == []
    assert failure is not None
    copied = tmp_path / "copy.jsonl"
    write_jsonl(copied, [{"id": "a"}])
    again, problems = read_jsonl(copied)
    assert problems == ()
    assert again[0]["id"] == "a"
