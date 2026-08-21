from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from sop_benchmark.io import read_jsonl
from sop_benchmark.ontology import ACTION_LABELS, ERROR_LABELS, ErrorType
from sop_benchmark.schema import ActionRecord, ErrorRecord, SequenceRecord


@dataclass(frozen=True)
class ClipIndex:
    sequence_id: str
    view_id: str
    video_path: str
    end_frame: int
    frame_indices: tuple[int, ...]
    label: str


def causal_indices(end_frame: int, clip_length: int, stride: int = 1) -> tuple[int, ...]:
    if end_frame < 0 or clip_length <= 0 or stride <= 0:
        raise ValueError("end_frame, clip_length, and stride must be positive")
    start = end_frame - (clip_length - 1) * stride
    return tuple(max(0, start + offset * stride) for offset in range(clip_length))


def make_action_clip_index(
    sequence_id: str,
    view_id: str,
    video_path: str | Path,
    end_frame: int,
    clip_length: int,
    label: str,
    stride: int = 1,
) -> ClipIndex:
    indices = causal_indices(end_frame, clip_length, stride)
    if indices[-1] > end_frame:
        raise AssertionError("causal clip contains a future frame")
    return ClipIndex(sequence_id, view_id, str(video_path), end_frame, indices, label)


def read_video_clip(index: ClipIndex, *, size: tuple[int, int] = (112, 112)):
    """Decode a causal BGR clip with OpenCV, imported lazily for CPU fixtures."""
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(index.video_path)
    if not capture.isOpened():
        raise OSError(f"could not open video {index.video_path!r}")
    frames = []
    try:
        for frame_index in index.frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"could not decode frame {frame_index} from {index.video_path!r}")
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            frames.append(frame[:, :, ::-1].copy())
    finally:
        capture.release()
    array = np.stack(frames).transpose(3, 0, 1, 2)
    return array


@dataclass(frozen=True)
class TrainingSample:
    clip: ClipIndex
    action_event: ActionRecord
    action_target: int
    error_target: int
    error_mask: bool


class NormalizedClipDataset:
    """Causal clips backed by normalized records and real or synthetic videos."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        split: str,
        clip_length: int,
        stride: int = 1,
        size: tuple[int, int] = (112, 112),
        action_labels: tuple[str, ...] = ACTION_LABELS,
        error_labels: tuple[str, ...] = ERROR_LABELS,
    ) -> None:
        root = Path(data_dir)
        sequences = [SequenceRecord.from_dict(row) for _, row in read_jsonl(root / "sequences.jsonl")]
        actions = [ActionRecord.from_dict(row) for _, row in read_jsonl(root / "actions.jsonl")]
        errors = [ErrorRecord.from_dict(row) for _, row in read_jsonl(root / "errors.jsonl")]
        self.size = size
        self.action_labels = action_labels
        self.error_labels = error_labels
        sequence_by_key = {record.key: record for record in sequences if record.split == split}
        errors_by_action: dict[str, ErrorRecord] = {}
        for error in errors:
            for event_id in error.action_event_ids:
                errors_by_action.setdefault(event_id, error)
        samples = []
        for action in actions:
            sequence = sequence_by_key.get(action.sequence_key)
            if sequence is None:
                continue
            clip = make_action_clip_index(
                action.sequence_id,
                action.view_id,
                sequence.video_path,
                action.end_frame - 1,
                clip_length,
                action.action,
                stride,
            )
            try:
                action_target = action_labels.index(action.action)
            except ValueError as exc:
                raise ValueError(f"action {action.action!r} is absent from configured label order") from exc
            matching_error = errors_by_action.get(action.event_id)
            if matching_error is not None:
                error_target = error_labels.index(matching_error.error_type)
                error_mask = True
            elif action.source.get("dataset") == "assembly101" and action.source.get("label") == "correct":
                error_target = error_labels.index(ErrorType.NONE.value)
                error_mask = True
            else:
                error_target = error_labels.index(ErrorType.NONE.value)
                error_mask = False
            samples.append(TrainingSample(clip, action, action_target, error_target, error_mask))
        if not samples:
            raise ValueError(f"no action samples found for split {split!r} in {root}")
        self.samples = tuple(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        import numpy as np
        import torch

        sample = self.samples[index]
        if sample.clip.video_path.startswith("synthetic://"):
            digest = hashlib.sha256(sample.action_event.event_id.encode("utf-8")).digest()
            base = int.from_bytes(digest[:4], "big")
            generator = np.random.default_rng(base)
            height, width = self.size[1], self.size[0]
            array = generator.integers(
                0,
                256,
                size=(3, len(sample.clip.frame_indices), height, width),
                dtype=np.uint8,
            )
            array[sample.action_target % 3] = np.clip(
                array[sample.action_target % 3].astype(np.int16) + 48, 0, 255
            ).astype(np.uint8)
        else:
            array = read_video_clip(sample.clip, size=self.size)
        tensor = torch.from_numpy(array).float().div_(255.0)
        mean = torch.tensor((0.43216, 0.394666, 0.37645)).view(3, 1, 1, 1)
        std = torch.tensor((0.22803, 0.22145, 0.216989)).view(3, 1, 1, 1)
        tensor = (tensor - mean) / std
        return tensor, sample.action_target, sample.error_target, sample.error_mask, sample

