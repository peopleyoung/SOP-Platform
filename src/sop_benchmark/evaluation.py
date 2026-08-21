from __future__ import annotations

import html
from pathlib import Path
from statistics import mean
from typing import Iterable

from sop_benchmark.io import read_json, read_jsonl, write_json
from sop_benchmark.metrics.actions import classification_metrics, edit_score, segmental_f1
from sop_benchmark.metrics.errors import error_metrics
from sop_benchmark.ontology import ERROR_LABELS, Action, ErrorType
from sop_benchmark.schema import ActionRecord, ErrorRecord, SequenceRecord


def evaluate_directories(
    ground_truth_dir: str | Path,
    prediction_dir: str | Path,
    report_dir: str | Path,
) -> dict[str, object]:
    ground_truth_root = Path(ground_truth_dir)
    prediction_root = Path(prediction_dir)
    sequences = [
        SequenceRecord.from_dict(row) for _, row in read_jsonl(ground_truth_root / "sequences.jsonl")
    ]
    targets = [ActionRecord.from_dict(row) for _, row in read_jsonl(ground_truth_root / "actions.jsonl")]
    predictions = [
        ActionRecord.from_dict(row) for _, row in read_jsonl(prediction_root / "actions.jsonl")
    ]
    target_errors = [
        ErrorRecord.from_dict(row) for _, row in read_jsonl(ground_truth_root / "errors.jsonl")
    ]
    predicted_errors = [
        ErrorRecord.from_dict(row) for _, row in read_jsonl(prediction_root / "errors.jsonl")
    ]

    target_frames = _frame_labels(sequences, targets)
    prediction_frames = _frame_labels(sequences, predictions)
    flat_targets: list[str] = []
    flat_predictions: list[str] = []
    edit_scores = []
    f1_at = {0.1: [], 0.25: [], 0.5: []}
    for key in sorted(target_frames):
        target = target_frames[key]
        prediction = prediction_frames[key]
        flat_targets.extend(target)
        flat_predictions.extend(prediction)
        edit_scores.append(edit_score(target, prediction))
        for overlap in f1_at:
            f1_at[overlap].append(segmental_f1(target, prediction, overlap))
    latency_path = prediction_root / "latency.json"
    latency = read_json(latency_path) if latency_path.is_file() else None
    result = {
        "action": {
            **classification_metrics(flat_targets, flat_predictions),
            "edit": mean(edit_scores) if edit_scores else None,
            "segmental_f1": {
                str(overlap): mean(values) if values else None for overlap, values in f1_at.items()
            },
        },
        "errors": error_metrics(
            target_errors,
            predicted_errors,
            labels=[label for label in ERROR_LABELS if label != ErrorType.NONE.value],
            total_duration_s=sum(sequence.duration_s for sequence in sequences),
        ),
        "latency": latency,
    }
    output = Path(report_dir)
    write_json(output / "metrics.json", result)
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(_render_html(result), encoding="utf-8")
    return result


def _frame_labels(
    sequences: Iterable[SequenceRecord], actions: Iterable[ActionRecord]
) -> dict[tuple[str, str], list[str]]:
    output = {
        sequence.key: [Action.IDLE_OTHER.value] * sequence.frame_count for sequence in sequences
    }
    for action in sorted(actions, key=lambda item: (item.sequence_id, item.view_id, item.start_frame)):
        frames = output.get(action.sequence_key)
        if frames is None:
            continue
        end = min(action.end_frame, len(frames))
        for frame in range(max(0, action.start_frame), end):
            frames[frame] = action.action
    return output


def _render_html(metrics: dict[str, object]) -> str:
    action = metrics["action"]
    errors = metrics["errors"]
    rows = []
    for label, values in errors["per_class"].items():
        if values.get("status") == "not_measured":
            cells = (label, "not_measured", "-", "-")
        else:
            cells = (label, f"{values['precision']:.3f}", f"{values['recall']:.3f}", f"{values['f1']:.3f}")
        rows.append("<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in cells) + "</tr>")
    return """<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><title>SOP benchmark report</title>
<style>body{{font:14px system-ui;margin:32px;color:#202124}}table{{border-collapse:collapse}}th,td{{padding:8px 12px;border:1px solid #dadce0;text-align:left}}h1{{font-size:22px}}h2{{font-size:17px;margin-top:28px}}</style></head>
<body><h1>SOP benchmark report</h1>
<h2>Action metrics</h2><table><tr><th>Macro F1</th><th>Micro F1</th><th>Edit</th></tr>
<tr><td>{macro:.3f}</td><td>{micro:.3f}</td><td>{edit:.3f}</td></tr></table>
<h2>Error metrics</h2><table><tr><th>Type</th><th>Precision</th><th>Recall</th><th>F1</th></tr>{rows}</table>
</body></html>\n""".format(
        macro=action["macro_f1"], micro=action["micro_f1"], edit=action["edit"], rows="".join(rows)
    )
