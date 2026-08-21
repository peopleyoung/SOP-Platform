from __future__ import annotations

from typing import Iterable, Sequence


def classification_metrics(targets: Sequence[str], predictions: Sequence[str]) -> dict[str, float]:
    if len(targets) != len(predictions):
        raise ValueError("targets and predictions must have equal length")
    labels = sorted(set(targets) | set(predictions))
    per_class: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = sum(target == label and prediction == label for target, prediction in zip(targets, predictions))
        fp = sum(target != label and prediction == label for target, prediction in zip(targets, predictions))
        fn = sum(target == label and prediction != label for target, prediction in zip(targets, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1}
    correct = sum(target == prediction for target, prediction in zip(targets, predictions))
    micro = correct / len(targets) if targets else 0.0
    return {
        "micro_precision": micro,
        "micro_recall": micro,
        "micro_f1": micro,
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(per_class) if per_class else 0.0,
        "per_class": per_class,
    }


def edit_score(targets: Sequence[str], predictions: Sequence[str]) -> float:
    """Normalized Levenshtein similarity after collapsing consecutive repeats."""
    target = _collapse(targets)
    prediction = _collapse(predictions)
    if not target and not prediction:
        return 1.0
    distance = [[0] * (len(prediction) + 1) for _ in range(len(target) + 1)]
    for i in range(len(target) + 1):
        distance[i][0] = i
    for j in range(len(prediction) + 1):
        distance[0][j] = j
    for i, target_label in enumerate(target, start=1):
        for j, prediction_label in enumerate(prediction, start=1):
            distance[i][j] = min(
                distance[i - 1][j] + 1,
                distance[i][j - 1] + 1,
                distance[i - 1][j - 1] + (target_label != prediction_label),
            )
    return 1.0 - distance[-1][-1] / max(len(target), len(prediction), 1)


def segmental_f1(targets: Sequence[str], predictions: Sequence[str], overlap: float) -> float:
    """Segmental F1 using one-to-one greedy IoU matching."""
    if not 0 < overlap <= 1:
        raise ValueError("overlap must be in (0, 1]")
    target_segments = _segments(targets)
    prediction_segments = _segments(predictions)
    matched: set[int] = set()
    true_positives = 0
    for start, end, label in prediction_segments:
        candidates = []
        for index, (target_start, target_end, target_label) in enumerate(target_segments):
            if index in matched or target_label != label:
                continue
            intersection = max(0, min(end, target_end) - max(start, target_start))
            union = max(end, target_end) - min(start, target_start)
            iou = intersection / union if union else 0.0
            if iou >= overlap:
                candidates.append((iou, index))
        if candidates:
            _, index = max(candidates)
            matched.add(index)
            true_positives += 1
    false_positives = len(prediction_segments) - true_positives
    false_negatives = len(target_segments) - true_positives
    if true_positives == 0:
        return 0.0
    return 2 * true_positives / (2 * true_positives + false_positives + false_negatives)


def _collapse(labels: Iterable[str]) -> list[str]:
    output: list[str] = []
    for label in labels:
        if not output or output[-1] != label:
            output.append(label)
    return output


def _segments(labels: Sequence[str]) -> list[tuple[int, int, str]]:
    if not labels:
        return []
    segments = []
    start = 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            segments.append((start, index, labels[start]))
            start = index
    return segments
