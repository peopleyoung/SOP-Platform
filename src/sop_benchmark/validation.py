from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, TypeVar

from sop_benchmark.io import DataReadError, read_jsonl
from sop_benchmark.schema import ActionRecord, ErrorRecord, RecordError, SequenceRecord


@dataclass(frozen=True)
class ValidationIssue:
    file: str
    row: int | None
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


RecordT = TypeVar("RecordT")


def _load_records(
    path: Path,
    decoder: Callable[[dict[str, object]], RecordT],
    issues: list[ValidationIssue],
) -> list[RecordT]:
    records: list[RecordT] = []
    try:
        for line_number, data in read_jsonl(path):
            try:
                records.append(decoder(data))
            except RecordError as exc:
                issues.append(ValidationIssue(str(path), line_number, str(exc)))
    except DataReadError as exc:
        issues.append(ValidationIssue(str(path), exc.line, exc.reason))
    return records


def validate_directory(data_dir: str | Path) -> list[ValidationIssue]:
    root = Path(data_dir)
    issues: list[ValidationIssue] = []
    required = {
        "sequences.jsonl": SequenceRecord.from_dict,
        "actions.jsonl": ActionRecord.from_dict,
        "errors.jsonl": ErrorRecord.from_dict,
    }
    for filename in required:
        if not (root / filename).is_file():
            issues.append(ValidationIssue(str(root / filename), None, "required file is missing"))
    if issues:
        return issues

    sequences = _load_records(root / "sequences.jsonl", SequenceRecord.from_dict, issues)
    actions = _load_records(root / "actions.jsonl", ActionRecord.from_dict, issues)
    errors = _load_records(root / "errors.jsonl", ErrorRecord.from_dict, issues)

    sequence_by_key: dict[tuple[str, str], SequenceRecord] = {}
    split_by_group: dict[str, str] = {}
    for record in sequences:
        if record.key in sequence_by_key:
            issues.append(
                ValidationIssue("sequences.jsonl", None, f"duplicate sequence/view {record.key!r}")
            )
        sequence_by_key[record.key] = record
        previous_split = split_by_group.setdefault(record.group_id, record.split)
        if previous_split != record.split:
            issues.append(
                ValidationIssue(
                    "sequences.jsonl",
                    None,
                    f"group {record.group_id!r} appears in both {previous_split!r} and {record.split!r}",
                )
            )

    event_ids: set[str] = set()
    for record in actions:
        sequence = sequence_by_key.get(record.sequence_key)
        if sequence is None:
            issues.append(
                ValidationIssue("actions.jsonl", None, f"unknown sequence/view {record.sequence_key!r}")
            )
        elif record.end_frame > sequence.frame_count:
            issues.append(
                ValidationIssue(
                    "actions.jsonl",
                    None,
                    f"event {record.event_id!r} ends after frame_count {sequence.frame_count}",
                )
            )
        if record.event_id in event_ids:
            issues.append(
                ValidationIssue("actions.jsonl", None, f"duplicate event_id {record.event_id!r}")
            )
        event_ids.add(record.event_id)

    error_ids: set[str] = set()
    for record in errors:
        sequence = sequence_by_key.get(record.sequence_key)
        if sequence is None:
            issues.append(
                ValidationIssue("errors.jsonl", None, f"unknown sequence/view {record.sequence_key!r}")
            )
        elif record.end_frame is not None and record.end_frame > sequence.frame_count:
            issues.append(
                ValidationIssue(
                    "errors.jsonl",
                    None,
                    f"error {record.error_id!r} ends after frame_count {sequence.frame_count}",
                )
            )
        missing_events = sorted(set(record.action_event_ids) - event_ids)
        if missing_events:
            issues.append(
                ValidationIssue(
                    "errors.jsonl",
                    None,
                    f"error {record.error_id!r} references unknown actions {missing_events!r}",
                )
            )
        if record.error_id in error_ids:
            issues.append(
                ValidationIssue("errors.jsonl", None, f"duplicate error_id {record.error_id!r}")
            )
        error_ids.add(record.error_id)
    return issues

