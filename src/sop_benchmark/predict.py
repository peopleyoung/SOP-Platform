from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

from sop_benchmark.io import write_json, write_jsonl
from sop_benchmark.ontology import ACTION_LABELS, ERROR_LABELS, ErrorType
from sop_benchmark.schema import ActionRecord, ErrorRecord


@dataclass(frozen=True)
class StreamingPrediction:
    frame: int
    action: str
    error: str
    latency_ms: float | None = None


def causal_prediction_frames(frames: Iterable[int]) -> list[int]:
    """Validate chronological inference timestamps and return them unchanged."""
    output = list(frames)
    if output != sorted(output):
        raise ValueError("streaming frames must be chronological")
    return output


def run_prediction(
    config: dict[str, Any], checkpoint_path: str | Path
) -> dict[str, Any]:
    import torch

    from sop_benchmark.datasets.clips import NormalizedClipDataset
    from sop_benchmark.models.video import build_video_model

    requested_device = str(config.get("device", "cpu"))
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    device = torch.device(requested_device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_video_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    dataset = NormalizedClipDataset(
        config["data_dir"],
        split=str(config.get("split", "validation")),
        clip_length=int(config.get("clip_length", 8)),
        stride=int(config.get("frame_stride", 1)),
        size=(int(config.get("width", 112)), int(config.get("height", 112))),
    )
    action_labels = tuple(config.get("action_labels", ACTION_LABELS))
    error_labels = tuple(config.get("error_labels", ERROR_LABELS))
    action_predictions: list[ActionRecord] = []
    error_predictions: list[ErrorRecord] = []
    latencies_ms = []
    with torch.no_grad():
        for index in range(len(dataset)):
            tensor, _, _, _, sample = dataset[index]
            started = perf_counter()
            output = model(tensor.unsqueeze(0).to(device))
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (perf_counter() - started) * 1000.0
            latencies_ms.append(latency_ms)
            action_probabilities = output.action_logits.softmax(dim=1)[0]
            error_probabilities = output.error_logits.softmax(dim=1)[0]
            action_index = int(action_probabilities.argmax().item())
            error_index = int(error_probabilities.argmax().item())
            source_action = sample.action_event
            predicted_event_id = f"prediction:{source_action.event_id}"
            action_predictions.append(
                ActionRecord(
                    event_id=predicted_event_id,
                    sequence_id=source_action.sequence_id,
                    view_id=source_action.view_id,
                    start_frame=source_action.start_frame,
                    end_frame=source_action.end_frame,
                    action=action_labels[action_index],
                    source={
                        "model": str(config.get("backbone", "tiny")),
                        "confidence": float(action_probabilities[action_index].cpu()),
                        "decision_frame": sample.clip.end_frame,
                        "causal_frame_indices": list(sample.clip.frame_indices),
                    },
                )
            )
            predicted_error = error_labels[error_index]
            if predicted_error != ErrorType.NONE.value:
                error_predictions.append(
                    ErrorRecord(
                        error_id=f"prediction-error:{source_action.event_id}",
                        sequence_id=source_action.sequence_id,
                        view_id=source_action.view_id,
                        error_type=predicted_error,
                        start_frame=source_action.start_frame,
                        end_frame=source_action.end_frame,
                        detected_at_frame=sample.clip.end_frame,
                        action_event_ids=(predicted_event_id,),
                        source={
                            "model": str(config.get("backbone", "tiny")),
                            "confidence": float(error_probabilities[error_index].cpu()),
                        },
                    )
                )
    output_dir = Path(
        config.get("prediction_dir", Path(config.get("run_dir", "runs/smoke")) / "predictions")
    )
    write_jsonl(output_dir / "actions.jsonl", (record.to_dict() for record in action_predictions))
    write_jsonl(output_dir / "errors.jsonl", (record.to_dict() for record in error_predictions))
    sorted_latencies = sorted(latencies_ms)
    latency = {
        "count": len(sorted_latencies),
        "model_ms_p50": _percentile(sorted_latencies, 0.50),
        "model_ms_p95": _percentile(sorted_latencies, 0.95),
        "device": str(device),
    }
    write_json(output_dir / "latency.json", latency)
    return {
        "ok": True,
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "actions": len(action_predictions),
        "errors": len(error_predictions),
        "latency": latency,
    }


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    index = min(len(values) - 1, max(0, round((len(values) - 1) * quantile)))
    return values[index]
