import json
from pathlib import Path

import pytest

from sop_benchmark.schema import ActionRecord, ErrorRecord, RecordError, SequenceRecord
from sop_benchmark.validation import validate_directory


def _sequence():
    return SequenceRecord(
        dataset="fixture",
        sequence_id="seq-1",
        view_id="cam-1",
        view_type="fixed_rgb",
        video_path="fixture.mp4",
        split="train",
        fps=10.0,
        frame_count=20,
        duration_s=2.0,
        group_id="group-1",
    )


@pytest.fixture
def project_fixture_dir():
    root = Path("tests/.runtime/normalized")
    root.mkdir(parents=True, exist_ok=True)
    for path in root.glob("*.jsonl"):
        path.unlink()
    yield root
    for path in root.glob("*.jsonl"):
        path.unlink()


def test_round_trip_and_references(project_fixture_dir):
    sequence = _sequence()
    action = ActionRecord("a-1", "seq-1", "cam-1", 2, 5, "insert_plug_fit", object="pin")
    error = ErrorRecord(
        "e-1", "seq-1", "cam-1", "wrong_order", 5, 7, action_event_ids=("a-1",)
    )
    for name, rows in (
        ("sequences.jsonl", [sequence.to_dict()]),
        ("actions.jsonl", [action.to_dict()]),
        ("errors.jsonl", [error.to_dict()]),
    ):
        (project_fixture_dir / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert validate_directory(project_fixture_dir) == []


def test_invalid_interval_is_rejected():
    try:
        ActionRecord("a", "s", "v", 5, 5, "insert_plug_fit").validate()
    except RecordError as exc:
        assert "interval" in str(exc)
    else:
        raise AssertionError("expected RecordError")


def test_cross_split_group_is_rejected(project_fixture_dir):
    first = _sequence().to_dict()
    second = {**first, "view_id": "cam-2", "split": "test"}
    (project_fixture_dir / "sequences.jsonl").write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n"
    )
    (project_fixture_dir / "actions.jsonl").write_text(
        json.dumps(ActionRecord("a", "seq-1", "cam-1", 0, 1, "idle_other").to_dict()) + "\n"
    )
    (project_fixture_dir / "errors.jsonl").write_text(
        json.dumps(ErrorRecord("e", "seq-1", "cam-1", "none", expected_step_id="step").to_dict()) + "\n"
    )
    issues = validate_directory(project_fixture_dir)
    assert any("both 'train' and 'test'" in issue.reason for issue in issues)
