"""Strict, all-string CSV parsing for official and split contracts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Iterator, Sequence

import pandas as pd

from .schema import DataContractError


def iter_strict_csv_rows(
    path: str | Path,
    expected_columns: Sequence[str],
    *,
    id_column: str = "id",
    require_unique_ids: bool = True,
) -> Iterator[tuple[str, ...]]:
    """Stream a CSV after exact-header, row-width, and canonical ID checks."""

    expected = tuple(expected_columns)
    if not expected or len(set(expected)) != len(expected):
        raise DataContractError("expected_columns must be a non-empty unique sequence")
    if id_column not in expected:
        raise DataContractError(f"id_column {id_column!r} is not in expected_columns")
    id_index = expected.index(id_column)
    seen_ids: set[str] = set()
    try:
        handle = Path(path).open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise DataContractError(f"unable to read CSV input: {type(exc).__name__}") from exc
    with handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise DataContractError("CSV input is empty") from exc
        except csv.Error as exc:
            raise DataContractError("CSV header is malformed") from exc
        if tuple(header) != expected:
            raise DataContractError(
                f"CSV header must exactly equal {list(expected)}; received {header}"
            )
        try:
            for row_number, row in enumerate(reader, start=2):
                if len(row) != len(expected):
                    raise DataContractError(
                        f"CSV row {row_number} has {len(row)} fields; expected {len(expected)}"
                    )
                identifier = row[id_index]
                if not identifier or not identifier.strip() or identifier != identifier.strip():
                    raise DataContractError(f"CSV row {row_number} has a non-canonical empty ID")
                if require_unique_ids and identifier in seen_ids:
                    raise DataContractError(f"CSV row {row_number} has a duplicate ID")
                seen_ids.add(identifier)
                yield tuple(row)
        except csv.Error as exc:
            raise DataContractError("CSV body is malformed") from exc


def read_strict_csv(
    path: str | Path,
    expected_columns: Sequence[str],
    *,
    id_column: str = "id",
    require_unique_ids: bool = True,
) -> pd.DataFrame:
    """Read a small contract CSV with string dtype and no NA coercion."""

    expected = tuple(expected_columns)
    validated_rows = list(
        iter_strict_csv_rows(
            path,
            expected,
            id_column=id_column,
            require_unique_ids=require_unique_ids,
        )
    )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != list(expected) or len(frame) != len(validated_rows):
        raise DataContractError("pandas CSV parse differs from strict stdlib CSV validation")
    if any(not isinstance(value, str) for value in frame.to_numpy().reshape(-1)):
        raise DataContractError("strict CSV parsing must produce strings for every field")
    return frame


class _BufferedTextCharacters:
    """Small buffered character stream with one-character lookahead."""

    def __init__(self, handle):
        self.handle = handle
        self.chunk = ""
        self.position = 0
        self.pushed_back: str | None = None

    def read(self) -> str | None:
        if self.pushed_back is not None:
            value = self.pushed_back
            self.pushed_back = None
            return value
        if self.position >= len(self.chunk):
            self.chunk = self.handle.read(64 * 1024)
            self.position = 0
            if not self.chunk:
                return None
        value = self.chunk[self.position]
        self.position += 1
        return value

    def unread(self, value: str | None) -> None:
        if value is None:
            return
        if self.pushed_back is not None:
            raise RuntimeError("CSV character stream supports only one character of lookahead")
        self.pushed_back = value

    def peek(self) -> str | None:
        value = self.read()
        self.unread(value)
        return value


def _materialize_csv_field(characters: list[str]) -> str:
    """Join one field only when its record is selected or needs validation."""
    return "".join(characters)


def _read_filtered_csv_record(
    stream: _BufferedTextCharacters,
    *,
    capture_field: Callable[[int], bool],
    on_field: Callable[[int, str | None], None],
) -> list[str | None] | None:
    """Parse one RFC-4180 record, leaving uncaptured field text unbuffered."""
    values: list[str | None] = []
    field_index = 0
    field_characters: list[str] | None = [] if capture_field(0) else None
    state = "start"
    record_started = False

    def append(value: str) -> None:
        if field_characters is not None:
            field_characters.append(value)

    def finish_field() -> None:
        nonlocal field_index, field_characters
        value = (
            _materialize_csv_field(field_characters)
            if field_characters is not None
            else None
        )
        values.append(value)
        on_field(field_index, value)
        field_index += 1
        field_characters = [] if capture_field(field_index) else None

    def finish_record_after_newline(character: str) -> list[str | None]:
        if character == "\r" and stream.peek() == "\n":
            stream.read()
        finish_field()
        return values

    while True:
        character = stream.read()
        if character is None:
            if state == "quoted":
                raise DataContractError("CSV body contains an unterminated quoted field")
            if not record_started and field_index == 0 and not values:
                return None
            finish_field()
            return values

        record_started = True
        if state == "start":
            if character == '"':
                state = "quoted"
            elif character == ",":
                finish_field()
            elif character in {"\r", "\n"}:
                return finish_record_after_newline(character)
            else:
                append(character)
                state = "unquoted"
        elif state == "unquoted":
            if character == ",":
                finish_field()
                state = "start"
            elif character in {"\r", "\n"}:
                return finish_record_after_newline(character)
            elif character == '"':
                raise DataContractError("CSV body contains a quote inside an unquoted field")
            else:
                append(character)
        elif state == "quoted":
            if character == '"':
                if stream.peek() == '"':
                    stream.read()
                    append('"')
                else:
                    state = "after_quote"
            else:
                append(character)
        else:  # after_quote
            if character == ",":
                finish_field()
                state = "start"
            elif character in {"\r", "\n"}:
                return finish_record_after_newline(character)
            else:
                raise DataContractError("CSV body contains characters after a closing quote")


def read_csv_filtered_by_id(
    path: str | Path,
    allowed_ids: set[str],
    id_column: str = "id",
    *,
    expected_columns: Sequence[str] | None = None,
    on_record_id: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Stream an RFC-4180 CSV, buffering non-ID fields only for allowed IDs.

    The ID field is materialized and checked before any following field is
    parsed. For rejected IDs, subsequent field characters are consumed by the
    CSV state machine without building field strings. If the header contains
    ``text`` or ``model``, both must appear after the ID column.
    """
    if not isinstance(allowed_ids, set) or any(not isinstance(value, str) for value in allowed_ids):
        raise DataContractError("allowed_ids must be a set of strings")
    if not isinstance(id_column, str) or not id_column:
        raise DataContractError("id_column must be a non-empty string")
    try:
        handle = Path(path).open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise DataContractError(f"unable to read CSV input: {type(exc).__name__}") from exc

    with handle:
        stream = _BufferedTextCharacters(handle)
        header_values = _read_filtered_csv_record(
            stream,
            capture_field=lambda _index: True,
            on_field=lambda _index, _value: None,
        )
        if header_values is None:
            raise DataContractError("CSV input is empty")
        header = tuple(str(value) for value in header_values)
        if not header or len(set(header)) != len(header):
            raise DataContractError("CSV header must contain unique columns")
        if id_column not in header:
            raise DataContractError(f"id_column {id_column!r} is not in the CSV header")
        if expected_columns is not None and header != tuple(expected_columns):
            raise DataContractError(
                f"CSV header must exactly equal {list(expected_columns)}; received {list(header)}"
            )
        id_index = header.index(id_column)
        for protected_column in ("text", "model"):
            if protected_column in header and header.index(protected_column) < id_index:
                raise DataContractError(
                    f"id_column {id_column!r} must precede {protected_column!r} for filtered CSV parsing"
                )

        selected_rows: list[list[str]] = []
        seen_ids: set[str] = set()
        record_count = 0
        while True:
            record_allowed = False
            record_id: str | None = None

            def should_capture(field_index: int) -> bool:
                return field_index <= id_index or record_allowed

            def validate_field(field_index: int, value: str | None) -> None:
                nonlocal record_allowed, record_id
                if field_index != id_index:
                    return
                if value is None or not value or not value.strip() or value != value.strip():
                    raise DataContractError(f"CSV record {record_count + 2} has a non-canonical empty ID")
                if value in seen_ids:
                    raise DataContractError(f"CSV record {record_count + 2} has a duplicate ID")
                seen_ids.add(value)
                record_id = value
                record_allowed = value in allowed_ids
                if on_record_id is not None:
                    on_record_id(value)

            values = _read_filtered_csv_record(
                stream,
                capture_field=should_capture,
                on_field=validate_field,
            )
            if values is None:
                break
            record_count += 1
            if len(values) != len(header):
                raise DataContractError(
                    f"CSV record {record_count + 1} has {len(values)} fields; expected {len(header)}"
                )
            if record_allowed:
                if record_id not in allowed_ids or any(value is None for value in values):
                    raise DataContractError("selected CSV record was not fully buffered")
                selected_rows.append([str(value) for value in values])

    frame = pd.DataFrame(selected_rows, columns=list(header), dtype=str)
    if any(not isinstance(value, str) for value in frame.to_numpy().reshape(-1)):
        raise DataContractError("filtered CSV parsing must produce strings for every selected field")
    return frame
