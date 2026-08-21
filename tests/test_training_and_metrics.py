from sop_benchmark.metrics.actions import edit_score, segmental_f1
from sop_benchmark.models.video import build_video_model
from sop_benchmark.datasets.clips import NormalizedClipDataset, causal_indices
from sop_benchmark.sop.conformance import SOPState
from sop_benchmark.schema import ActionRecord


def test_metrics_are_bounded():
    assert 0 <= edit_score(["a", "a", "b"], ["a", "b", "b"]) <= 1
    assert segmental_f1(["a", "a", "b"], ["a", "a", "b"], 0.5) == 1.0


def test_sop_state_detects_order_and_repeat():
    state = SOPState.from_dict(
        {
            "steps": [
                {"step_id": "one", "action": "pick_grasp", "object": "pin"},
                {"step_id": "two", "action": "insert_plug_fit", "object": "pin", "predecessors": ["one"]},
            ]
        }
    )
    wrong = state.consume(ActionRecord("a-2", "s", "v", 0, 1, "insert_plug_fit", object="pin"))
    assert wrong is not None and wrong.error_type.value == "wrong_order"
    assert state.consume(ActionRecord("a-1", "s", "v", 1, 2, "pick_grasp", object="pin")) is None
    assert state.consume(ActionRecord("a-3", "s", "v", 2, 3, "pick_grasp", object="pin")) is not None


def test_tiny_model_has_two_heads():
    import torch

    model = build_video_model({"backbone": "tiny", "action_classes": 14, "error_classes": 8})
    output = model(torch.zeros(2, 3, 4, 16, 16))
    assert tuple(output.action_logits.shape) == (2, 14)
    assert tuple(output.error_logits.shape) == (2, 8)


def test_normalized_clip_dataset_is_causal_and_masks_unknown_errors():
    dataset = NormalizedClipDataset(
        "tests/fixtures/normalized", split="validation", clip_length=4, size=(16, 16)
    )
    tensor, action, error, mask, sample = dataset[0]
    assert tuple(tensor.shape) == (3, 4, 16, 16)
    assert sample.clip.frame_indices[-1] == sample.clip.end_frame
    assert all(frame <= sample.clip.end_frame for frame in sample.clip.frame_indices)
    assert mask is False
    assert causal_indices(2, 4) == (0, 0, 1, 2)
