from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

from sop_benchmark.ontology import map_action_label
from sop_benchmark.schema import ActionRecord, SequenceRecord


def _read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _split_for_video(video_name: str, train_names: set[str], test_names: set[str]) -> str:
    if video_name in train_names:
        return "train"
    if video_name in test_names:
        return "test"
    return "validation"


def convert_sqlite(
    dataset_root: str | Path,
    output_root: str | Path,
    *,
    camera: str = "dev3",
    db_filename: str = "ikea_annotation_db_full",
    split_train: str = "train_cross_env.txt",
    split_test: str = "test_cross_env.txt",
) -> tuple[list[SequenceRecord], list[ActionRecord]]:
    """Convert the official IKEA ASM SQLite annotations.

    This adapter intentionally writes no video data. It accepts the official
    repository layout and emits normalized JSONL rows for one fixed camera.
    """
    root = Path(dataset_root)
    index_root = root / "indexing_files"
    action_labels = _read_lines(index_root / "atomic_action_list.txt")
    relation_rows = [line.split() for line in _read_lines(index_root / "action_object_relation_list.txt")]
    train_names = set(_read_lines(index_root / split_train))
    test_names = set(_read_lines(index_root / split_test))
    if len(action_labels) != len(relation_rows):
        raise ValueError("IKEA ASM action and object relation indexes have different lengths")
    sorted_pairs = sorted(zip(action_labels, relation_rows), key=lambda item: item[0])
    relation_to_label: dict[tuple[int, int], tuple[int, str]] = {}
    for class_id, (label, relation) in enumerate(sorted_pairs, start=1):
        if len(relation) != 2:
            raise ValueError(f"invalid IKEA ASM action-object relation row: {relation!r}")
        key = int(relation[0]), int(relation[1])
        if key in relation_to_label:
            raise ValueError(f"duplicate IKEA ASM action-object relation: {key!r}")
        relation_to_label[key] = (class_id, label)

    db_path = root / db_filename
    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        videos = db.execute(
            "SELECT * FROM videos WHERE annotated = 1 AND camera = ?", (camera,)
        ).fetchall()
        sequences: list[SequenceRecord] = []
        actions: list[ActionRecord] = []
        for video in videos:
            video_path = str(video["video_path"])
            video_name = "/".join(video_path.split("/")[:2])
            frame_count = int(video["nframes"])
            sequence_id = video_name
            sequence = SequenceRecord(
                dataset="ikea_asm",
                sequence_id=sequence_id,
                view_id=camera,
                view_type="fixed_rgb",
                video_path=str(root / video_path / "scan_video.avi"),
                split=_split_for_video(video_name, train_names, test_names),
                fps=float(video["fps"]) if "fps" in video.keys() and video["fps"] else 30.0,
                frame_count=frame_count,
                duration_s=frame_count / (float(video["fps"]) if "fps" in video.keys() and video["fps"] else 30.0),
                group_id=sequence_id,
                metadata={"camera": camera, "source_video_path": video_path},
            )
            sequence.validate()
            sequences.append(sequence)
            annotations = db.execute(
                "SELECT * FROM annotations WHERE video_id = ? ORDER BY starting_frame",
                (video["id"],),
            ).fetchall()
            for index, annotation in enumerate(annotations, start=1):
                atomic_id = int(annotation["atomic_action_id"])
                object_id = int(annotation["object_id"])
                relation = (atomic_id, object_id)
                if relation not in relation_to_label:
                    raise ValueError(f"unknown IKEA ASM action-object relation {relation!r}")
                source_class_id, source_label = relation_to_label[relation]
                mapped = map_action_label(source_label)
                start_frame = int(annotation["starting_frame"])
                end_frame = min(int(annotation["ending_frame"]), frame_count)
                if end_frame <= start_frame:
                    continue
                record = ActionRecord(
                    event_id=f"{sequence_id}:{camera}:{index}",
                    sequence_id=sequence_id,
                    view_id=camera,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    action=mapped.action.value,
                    object=mapped.object_name,
                    source={
                        "dataset": "ikea_asm",
                        "source_class_id": source_class_id,
                        "atomic_action_id": atomic_id,
                        "source_label": source_label,
                        "object_id": object_id,
                        "ambiguous": mapped.ambiguous,
                    },
                )
                record.validate()
                actions.append(record)
        output = Path(output_root)
        from sop_benchmark.io import write_jsonl

        write_jsonl(output / "sequences.jsonl", (record.to_dict() for record in sequences))
        write_jsonl(output / "actions.jsonl", (record.to_dict() for record in actions))
        write_jsonl(output / "errors.jsonl", ())
        return sequences, actions
    finally:
        db.close()
