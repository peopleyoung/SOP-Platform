from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from sop_benchmark.schema import ErrorRecord


def error_metrics(
    targets: Iterable[ErrorRecord],
    predictions: Iterable[ErrorRecord],
    *,
    overlap: float = 0.1,
    total_duration_s: float | None = None,
    labels: Iterable[str] | None = None,
) -> dict[str, object]:
    target_list = list(targets)
    prediction_list = list(predictions)
    used: set[int] = set()
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    delays: list[int] = []
    for prediction in prediction_list:
        candidates = []
        for index, target in enumerate(target_list):
            if index in used or target.error_type != prediction.error_type:
                continue
            if target.sequence_key != prediction.sequence_key:
                continue
            if _overlap(target, prediction) >= overlap:
                candidates.append((index, _overlap(target, prediction)))
        if candidates:
            index, _ = max(candidates, key=lambda item: item[1])
            used.add(index)
            counts[prediction.error_type]["tp"] += 1
            if prediction.detected_at_frame is not None and target.start_frame is not None:
                delays.append(max(0, prediction.detected_at_frame - target.start_frame))
        else:
            counts[prediction.error_type]["fp"] += 1
    for index, target in enumerate(target_list):
        if index not in used:
            counts[target.error_type]["fn"] += 1
    per_class = {}
    requested_labels = sorted(set(labels or counts) | set(counts))
    target_labels = {record.error_type for record in target_list}
    for label in requested_labels:
        if label not in target_labels:
            per_class[label] = {
                "status": "not_measured",
                "reason": "no ground-truth coverage",
            }
            continue
        values = counts[label]
        tp, fp, fn = values["tp"], values["fp"], values["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {**values, "precision": precision, "recall": recall, "f1": f1}
    false_alarm_hours = None
    if total_duration_s is not None and total_duration_s > 0:
        false_alarm_hours = sum(item["fp"] for item in counts.values()) / (total_duration_s / 3600.0)
    return {
        "per_class": per_class,
        "mean_delay_frames": sum(delays) / len(delays) if delays else None,
        "false_alarms_per_hour": false_alarm_hours,
    }


def _overlap(left: ErrorRecord, right: ErrorRecord) -> float:
    if left.start_frame is None or right.start_frame is None:
        if left.expected_step_id and left.expected_step_id == right.expected_step_id:
            return 1.0
        return 0.0
    intersection = max(0, min(left.end_frame, right.end_frame) - max(left.start_frame, right.start_frame))
    union = max(left.end_frame, right.end_frame) - min(left.start_frame, right.start_frame)
    return intersection / union if union else 0.0
