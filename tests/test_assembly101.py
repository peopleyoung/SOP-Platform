import shutil
from pathlib import Path

from sop_benchmark.datasets.assembly101 import convert_mistake_directory, convert_mistake_rows
from sop_benchmark.validation import validate_directory


def test_assembly101_conversion_maps_actions_and_errors():
    actions, errors = convert_mistake_rows(
        [
            ["10", "20", "attach", "body", "chassis", "mistake", "wrong order"],
            ["20", "30", "detach", "body", "chassis", "correction", ""],
            ["30", "40", "attach", "wheel", "chassis", "correct", ""],
        ],
        sequence_id="seq",
        view_id="fixed_rgb",
    )
    assert [action.action for action in actions] == ["attach_assemble", "detach_remove_pull", "attach_assemble"]
    assert errors[0].error_type == "wrong_order"
    assert errors[1].error_type == "correction"
    assert errors[0].action_event_ids == ("assembly101-action-1",)


def test_assembly101_public_spelling_variants_and_zero_length_correction_are_explicit():
    actions, errors = convert_mistake_rows(
        [
            ["10", "20", "attach", "body", "chassis", "mistake", "previous one is a mistake"],
            ["20", "20", "detach", "body", "chassis", "correction", ""],
        ],
        sequence_id="seq",
        view_id="fixed_rgb",
    )
    assert errors[0].error_type == "wrong_order"
    assert actions[1].end_frame == 21
    assert actions[1].source["interval_repair"] == "expanded_zero_length_correction_to_one_frame"


def test_assembly101_batch_conversion_keeps_synchronized_views_together():
    output = Path("tests/.runtime/assembly101-batch")
    if output.exists():
        shutil.rmtree(output)
    sequences, actions, errors = convert_mistake_directory(
        "tests/fixtures/assembly101",
        "tests/fixtures/assembly101/views.json",
        output,
    )
    assert len(sequences) == 2
    assert len(actions) == 6
    assert len(errors) == 4
    assert {record.group_id for record in sequences} == {"mistakes"}
    assert len({record.event_id for record in actions}) == 6
    assert validate_directory(output) == []
    shutil.rmtree(output)
