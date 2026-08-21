from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from sop_benchmark.io import read_json, write_jsonl
from sop_benchmark.ontology import Action, Correctness, MappedAction, map_assembly_action, map_mistake_remark
from sop_benchmark.schema import ActionRecord, ErrorRecord, SequenceRecord


def _int_frame(value: str) -> int:
    frame = int(float(value))
    if frame < 0:
        raise ValueError(f"frame must be non-negative: {value!r}")
    return frame


def convert_mistake_rows(
    rows: Iterable[dict[str, str] | list[str] | tuple[str, ...]],
    *,
    sequence_id: str,
    view_id: str,
    fps: float = 30.0,
    event_prefix: str = "assembly101-action",
    error_prefix: str = "assembly101-error",
) -> tuple[list[ActionRecord], list[ErrorRecord]]:
    """Convert the public headerless Assembly101 mistake rows.

    The source CSV has seven columns: start, end, verb, this, that, label,
    remark. Rows are retained even when they are correct, while only mistake
    and correction rows become error records.
    """
    actions: list[ActionRecord] = []
    errors: list[ErrorRecord] = []
    for index, raw in enumerate(rows):
        if isinstance(raw, dict):
            values = [
                raw.get("start", ""),
                raw.get("end", ""),
                raw.get("verb", ""),
                raw.get("this", ""),
                raw.get("that", ""),
                raw.get("label", ""),
                raw.get("remark", ""),
            ]
        else:
            values = list(raw)
        if len(values) < 6:
            raise ValueError(f"Assembly101 row {index + 1} has fewer than 6 columns")
        values += [""] * (7 - len(values))
        start, end, verb, object_name, target, label, remark = values[:7]
        start_frame = _int_frame(start)
        end_frame = _int_frame(end)
        correctness = label.strip().lower()
        interval_repair = None
        if end_frame == start_frame and correctness == Correctness.CORRECTION.value:
            end_frame = start_frame + 1
            interval_repair = "expanded_zero_length_correction_to_one_frame"
        elif end_frame <= start_frame:
            raise ValueError(f"Assembly101 row {index + 1} has an empty interval")
        try:
            mapped = map_assembly_action(verb, object_name)
            mapping_status = "mapped"
        except ValueError:
            if correctness != Correctness.CORRECTION.value:
                raise
            mapped = MappedAction(Action.IDLE_OTHER, object_name.strip() or None, ambiguous=True)
            mapping_status = "unknown_verb_on_correction"
        event_id = f"{event_prefix}-{index + 1}"
        action = ActionRecord(
            event_id=event_id,
            sequence_id=sequence_id,
            view_id=view_id,
            start_frame=start_frame,
            end_frame=end_frame,
            action=mapped.action.value,
            object=mapped.object_name,
            target=target.strip() or None,
            source={
                "verb": verb,
                "this": object_name,
                "that": target,
                "label": label,
                "remark": remark,
                "dataset": "assembly101",
                "mapping_status": mapping_status,
                "source_start_frame": _int_frame(start),
                "source_end_frame": _int_frame(end),
                "interval_repair": interval_repair,
            },
        )
        actions.append(action)
        if correctness in {Correctness.MISTAKE.value, Correctness.CORRECTION.value}:
            error_type = map_mistake_remark(label, remark)
            if error_type is None:
                continue
            errors.append(
                ErrorRecord(
                    error_id=f"{error_prefix}-{index + 1}",
                    sequence_id=sequence_id,
                    view_id=view_id,
                    error_type=error_type.value,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    action_event_ids=(event_id,),
                    source={
                        "label": label,
                        "remark": remark,
                        "verb": verb,
                        "this": object_name,
                        "that": target,
                        "dataset": "assembly101",
                        "source_start_frame": _int_frame(start),
                        "source_end_frame": _int_frame(end),
                        "interval_repair": interval_repair,
                    },
                )
            )
        elif correctness != Correctness.CORRECT.value:
            raise ValueError(f"Assembly101 row {index + 1} has unknown label {label!r}")
    return actions, errors


def read_mistake_csv(
    path: str | Path,
    *,
    sequence_id: str | None = None,
    view_id: str = "fixed_rgb",
    event_prefix: str = "assembly101-action",
    error_prefix: str = "assembly101-error",
) -> tuple[list[ActionRecord], list[ErrorRecord]]:
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle)
        return convert_mistake_rows(
            rows,
            sequence_id=sequence_id or source.stem,
            view_id=view_id,
            event_prefix=event_prefix,
            error_prefix=error_prefix,
        )


def convert_mistake_file(
    source_csv: str | Path,
    output_root: str | Path,
    *,
    sequence_id: str | None = None,
    view_id: str,
    split: str,
    video_path: str,
    fps: float = 30.0,
    frame_count: int | None = None,
) -> tuple[SequenceRecord, list[ActionRecord], list[ErrorRecord]]:
    actions, errors = read_mistake_csv(source_csv, sequence_id=sequence_id, view_id=view_id)
    resolved_sequence_id = sequence_id or Path(source_csv).stem
    inferred_frames = max((action.end_frame for action in actions), default=0)
    total_frames = frame_count or inferred_frames
    if total_frames <= 0:
        raise ValueError("frame_count cannot be inferred from an empty annotation file")
    sequence = SequenceRecord(
        dataset="assembly101",
        sequence_id=resolved_sequence_id,
        view_id=view_id,
        view_type="fixed_rgb",
        video_path=video_path,
        split=split,
        fps=fps,
        frame_count=total_frames,
        duration_s=total_frames / fps,
        group_id=resolved_sequence_id,
        metadata={"source_annotation": str(source_csv)},
    )
    output = Path(output_root)
    write_jsonl(output / "sequences.jsonl", (sequence.to_dict(),))
    write_jsonl(output / "actions.jsonl", (record.to_dict() for record in actions))
    write_jsonl(output / "errors.jsonl", (record.to_dict() for record in errors))
    return sequence, actions, errors


def convert_mistake_directory(
    annotation_dir: str | Path,
    view_manifest: str | Path,
    output_root: str | Path,
) -> tuple[list[SequenceRecord], list[ActionRecord], list[ErrorRecord]]:
    """Convert multiple synchronized fixed views from a JSON view manifest."""
    root = Path(annotation_dir)
    manifest = read_json(view_manifest)
    entries = manifest.get("sequences") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("view manifest must contain a non-empty 'sequences' list")
    sequences: list[SequenceRecord] = []
    actions: list[ActionRecord] = []
    errors: list[ErrorRecord] = []
    seen_views: set[tuple[str, str]] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each view manifest entry must be an object")
        sequence_id = str(entry["sequence_id"])
        view_id = str(entry["view_id"])
        key = sequence_id, view_id
        if key in seen_views:
            raise ValueError(f"duplicate sequence/view in manifest: {key!r}")
        seen_views.add(key)
        view_type = str(entry.get("view_type", "fixed_rgb"))
        if view_type != "fixed_rgb":
            raise ValueError(f"Assembly101 primary benchmark requires fixed_rgb, got {view_type!r}")
        fps = float(entry.get("fps", 30.0))
        frame_count = int(entry["frame_count"])
        annotation_path = root / f"{sequence_id}.csv"
        if not annotation_path.is_file():
            raise ValueError(f"missing annotation CSV for sequence {sequence_id!r}")
        prefix = f"{sequence_id}:{view_id}"
        converted_actions, converted_errors = read_mistake_csv(
            annotation_path,
            sequence_id=sequence_id,
            view_id=view_id,
            event_prefix=f"{prefix}:action",
            error_prefix=f"{prefix}:error",
        )
        if converted_actions and max(action.end_frame for action in converted_actions) > frame_count:
            raise ValueError(f"annotations exceed frame_count for {key!r}")
        sequence = SequenceRecord(
            dataset="assembly101",
            sequence_id=sequence_id,
            view_id=view_id,
            view_type="fixed_rgb",
            video_path=str(entry["video_path"]),
            split=str(entry["split"]),
            fps=fps,
            frame_count=frame_count,
            duration_s=frame_count / fps,
            group_id=str(entry.get("group_id", sequence_id)),
            metadata={"source_annotation": str(annotation_path)},
        )
        sequence.validate()
        sequences.append(sequence)
        actions.extend(converted_actions)
        errors.extend(converted_errors)
    output = Path(output_root)
    write_jsonl(output / "sequences.jsonl", (record.to_dict() for record in sequences))
    write_jsonl(output / "actions.jsonl", (record.to_dict() for record in actions))
    write_jsonl(output / "errors.jsonl", (record.to_dict() for record in errors))
    return sequences, actions, errors


def audit_mistake_directory(annotation_dir: str | Path) -> dict[str, Any]:
    root = Path(annotation_dir)
    files = sorted(root.glob("*.csv"))
    stats: dict[str, Any] = {
        "files": len(files),
        "rows": 0,
        "converted_rows": 0,
        "verbs": Counter(),
        "labels": Counter(),
        "remarks": Counter(),
        "issues": [],
    }
    for path in files:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for line_number, row in enumerate(csv.reader(handle), start=1):
                stats["rows"] += 1
                if len(row) >= 3:
                    stats["verbs"][row[2].strip()] += 1
                if len(row) >= 6:
                    stats["labels"][row[5].strip()] += 1
                if len(row) >= 7:
                    stats["remarks"][row[6].strip()] += 1
                try:
                    convert_mistake_rows(
                        [row],
                        sequence_id=path.stem,
                        view_id="audit",
                        event_prefix=f"audit-{line_number}",
                        error_prefix=f"audit-error-{line_number}",
                    )
                    stats["converted_rows"] += 1
                except (TypeError, ValueError) as exc:
                    stats["issues"].append(
                        {"file": path.name, "row": line_number, "reason": str(exc), "values": row}
                    )
    for key in ("verbs", "labels", "remarks"):
        stats[key] = dict(sorted(stats[key].items()))
    return stats
