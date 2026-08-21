from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from sop_benchmark.ontology import ErrorType
from sop_benchmark.schema import ActionRecord, ErrorRecord


@dataclass(frozen=True)
class SOPStep:
    step_id: str
    action: str
    object: str | None = None
    target: str | None = None
    tool: str | None = None
    optional: bool = False
    repeatable: bool = False
    predecessors: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SOPStep":
        return cls(
            step_id=str(data["step_id"]),
            action=str(data["action"]),
            object=data.get("object"),
            target=data.get("target"),
            tool=data.get("tool"),
            optional=bool(data.get("optional", False)),
            repeatable=bool(data.get("repeatable", False)),
            predecessors=tuple(str(value) for value in data.get("predecessors", [])),
        )


@dataclass(frozen=True)
class ConformanceDecision:
    error_type: ErrorType
    step_id: str | None
    reason: str
    action_event_id: str


@dataclass
class SOPState:
    steps: tuple[SOPStep, ...]
    completed: set[str] = field(default_factory=set)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SOPState":
        steps = tuple(SOPStep.from_dict(item) for item in data.get("steps", []))
        if not steps:
            raise ValueError("SOP must contain at least one step")
        ids = [step.step_id for step in steps]
        if len(ids) != len(set(ids)):
            raise ValueError("SOP step IDs must be unique")
        known = set(ids)
        for step in steps:
            unknown = set(step.predecessors) - known
            if unknown:
                raise ValueError(f"step {step.step_id!r} references unknown predecessors {sorted(unknown)!r}")
        return cls(steps=steps)

    def consume(
        self, action: ActionRecord, *, match_relations: bool = True
    ) -> ConformanceDecision | None:
        matching = [
            step for step in self.steps if _matches(step, action, match_relations=match_relations)
        ]
        if not matching:
            return ConformanceDecision(
                ErrorType.UNNECESSARY_OR_REPEATED,
                None,
                "action does not match any SOP step",
                action.event_id,
            )
        step = next((item for item in matching if item.step_id not in self.completed), matching[0])
        if step.step_id in self.completed and not step.repeatable:
            return ConformanceDecision(
                ErrorType.UNNECESSARY_OR_REPEATED,
                step.step_id,
                "non-repeatable step was observed again",
                action.event_id,
            )
        missing = [predecessor for predecessor in step.predecessors if predecessor not in self.completed]
        if missing:
            return ConformanceDecision(
                ErrorType.WRONG_ORDER,
                step.step_id,
                f"required predecessors are incomplete: {missing}",
                action.event_id,
            )
        self.completed.add(step.step_id)
        return None

    def flush_omissions(self) -> list[ConformanceDecision]:
        decisions = []
        for step in self.steps:
            if step.optional or step.step_id in self.completed:
                continue
            decisions.append(
                ConformanceDecision(
                    ErrorType.OMITTED_STEP,
                    step.step_id,
                    "required step was not observed",
                    "",
                )
            )
        return decisions


def decisions_to_records(
    decisions: Iterable[ConformanceDecision],
    *,
    sequence_id: str,
    view_id: str,
    frame: int | None = None,
) -> list[ErrorRecord]:
    records = []
    for index, decision in enumerate(decisions, start=1):
        records.append(
            ErrorRecord(
                error_id=f"conformance-{sequence_id}-{index}",
                sequence_id=sequence_id,
                view_id=view_id,
                error_type=decision.error_type.value,
                start_frame=frame if frame is not None else None,
                end_frame=frame + 1 if frame is not None else None,
                detected_at_frame=frame,
                action_event_ids=(decision.action_event_id,) if decision.action_event_id else (),
                expected_step_id=decision.step_id,
                source={"reason": decision.reason, "engine": "sop_conformance"},
            )
        )
    return records


def _matches(step: SOPStep, action: ActionRecord, *, match_relations: bool = True) -> bool:
    if step.action != action.action:
        return False
    if not match_relations:
        return True
    for expected, observed in ((step.object, action.object), (step.target, action.target), (step.tool, action.tool)):
        if expected is not None and expected != observed:
            return False
    return True
