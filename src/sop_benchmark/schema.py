from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from sop_benchmark.ontology import Action, ErrorType


SCHEMA_VERSION = "1.0"
SPLITS = {"train", "validation", "test"}
VIEW_TYPES = {"fixed_rgb", "egocentric_rgb", "depth", "unknown"}


class RecordError(ValueError):
    pass


def _required(data: Mapping[str, Any], key: str) -> Any:
    if key not in data:
        raise RecordError(f"missing required field {key!r}")
    return data[key]


def _optional_text(value: Any, field_name: str) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise RecordError(f"{field_name} must be a string or null")
    return value


@dataclass(frozen=True)
class SequenceRecord:
    dataset: str
    sequence_id: str
    view_id: str
    view_type: str
    video_path: str
    split: str
    fps: float
    frame_count: int
    duration_s: float
    group_id: str
    schema_version: str = SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SequenceRecord":
        try:
            record = cls(
                schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
                dataset=str(_required(data, "dataset")),
                sequence_id=str(_required(data, "sequence_id")),
                view_id=str(_required(data, "view_id")),
                view_type=str(_required(data, "view_type")),
                video_path=str(_required(data, "video_path")),
                split=str(_required(data, "split")),
                fps=float(_required(data, "fps")),
                frame_count=int(_required(data, "frame_count")),
                duration_s=float(_required(data, "duration_s")),
                group_id=str(_required(data, "group_id")),
                metadata=dict(data.get("metadata", {})),
            )
        except (TypeError, ValueError) as exc:
            raise RecordError(str(exc)) from exc
        record.validate()
        return record

    @property
    def key(self) -> tuple[str, str]:
        return self.sequence_id, self.view_id

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise RecordError(f"unsupported schema_version {self.schema_version!r}")
        if not self.dataset or not self.sequence_id or not self.view_id:
            raise RecordError("dataset, sequence_id, and view_id must be non-empty")
        if self.view_type not in VIEW_TYPES:
            raise RecordError(f"unknown view_type {self.view_type!r}")
        if self.split not in SPLITS:
            raise RecordError(f"unknown split {self.split!r}")
        if self.fps <= 0 or self.frame_count <= 0 or self.duration_s <= 0:
            raise RecordError("fps, frame_count, and duration_s must be positive")
        expected_duration = self.frame_count / self.fps
        tolerance = max(1.0 / self.fps, expected_duration * 0.01)
        if abs(self.duration_s - expected_duration) > tolerance:
            raise RecordError("duration_s is inconsistent with frame_count and fps")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionRecord:
    event_id: str
    sequence_id: str
    view_id: str
    start_frame: int
    end_frame: int
    action: str
    object: str | None = None
    target: str | None = None
    tool: str | None = None
    source: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ActionRecord":
        try:
            record = cls(
                schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
                event_id=str(_required(data, "event_id")),
                sequence_id=str(_required(data, "sequence_id")),
                view_id=str(_required(data, "view_id")),
                start_frame=int(_required(data, "start_frame")),
                end_frame=int(_required(data, "end_frame")),
                action=str(_required(data, "action")),
                object=_optional_text(data.get("object"), "object"),
                target=_optional_text(data.get("target"), "target"),
                tool=_optional_text(data.get("tool"), "tool"),
                source=dict(data.get("source", {})),
            )
        except (TypeError, ValueError) as exc:
            raise RecordError(str(exc)) from exc
        record.validate()
        return record

    @property
    def sequence_key(self) -> tuple[str, str]:
        return self.sequence_id, self.view_id

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise RecordError(f"unsupported schema_version {self.schema_version!r}")
        if not self.event_id:
            raise RecordError("event_id must be non-empty")
        if self.start_frame < 0 or self.end_frame <= self.start_frame:
            raise RecordError("action interval must be non-negative and non-empty")
        try:
            Action(self.action)
        except ValueError as exc:
            raise RecordError(f"unknown action {self.action!r}") from exc

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ErrorRecord:
    error_id: str
    sequence_id: str
    view_id: str
    error_type: str
    start_frame: int | None = None
    end_frame: int | None = None
    detected_at_frame: int | None = None
    action_event_ids: tuple[str, ...] = ()
    expected_step_id: str | None = None
    source: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ErrorRecord":
        try:
            record = cls(
                schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
                error_id=str(_required(data, "error_id")),
                sequence_id=str(_required(data, "sequence_id")),
                view_id=str(_required(data, "view_id")),
                error_type=str(_required(data, "error_type")),
                start_frame=(
                    None if data.get("start_frame") is None else int(data["start_frame"])
                ),
                end_frame=None if data.get("end_frame") is None else int(data["end_frame"]),
                detected_at_frame=(
                    None
                    if data.get("detected_at_frame") is None
                    else int(data["detected_at_frame"])
                ),
                action_event_ids=tuple(str(value) for value in data.get("action_event_ids", [])),
                expected_step_id=_optional_text(data.get("expected_step_id"), "expected_step_id"),
                source=dict(data.get("source", {})),
            )
        except (TypeError, ValueError) as exc:
            raise RecordError(str(exc)) from exc
        record.validate()
        return record

    @property
    def sequence_key(self) -> tuple[str, str]:
        return self.sequence_id, self.view_id

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise RecordError(f"unsupported schema_version {self.schema_version!r}")
        if not self.error_id:
            raise RecordError("error_id must be non-empty")
        try:
            ErrorType(self.error_type)
        except ValueError as exc:
            raise RecordError(f"unknown error_type {self.error_type!r}") from exc
        if (self.start_frame is None) != (self.end_frame is None):
            raise RecordError("start_frame and end_frame must both be set or both be null")
        if self.start_frame is not None:
            if self.start_frame < 0 or self.end_frame <= self.start_frame:
                raise RecordError("error interval must be non-negative and non-empty")
        elif self.expected_step_id is None:
            raise RecordError("an interval or expected_step_id is required")
        if self.detected_at_frame is not None and self.detected_at_frame < 0:
            raise RecordError("detected_at_frame must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action_event_ids"] = list(self.action_event_ids)
        return data

