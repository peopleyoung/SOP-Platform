from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Action(str, Enum):
    IDLE_OTHER = "idle_other"
    INSPECT = "inspect"
    PICK_GRASP = "pick_grasp"
    PLACE_PUT = "place_put"
    MOVE_APPROACH = "move_approach"
    HOLD = "hold"
    ALIGN_POSITION = "align_position"
    INSERT_PLUG_FIT = "insert_plug_fit"
    ATTACH_ASSEMBLE = "attach_assemble"
    DETACH_REMOVE_PULL = "detach_remove_pull"
    TIGHTEN_SCREW = "tighten_screw"
    LOOSEN_UNSCREW = "loosen_unscrew"
    ROTATE_FLIP = "rotate_flip"
    SLIDE_PUSH = "slide_push"


class ErrorType(str, Enum):
    NONE = "none"
    OMITTED_STEP = "omitted_step"
    WRONG_ORDER = "wrong_order"
    WRONG_OBJECT_OR_TOOL = "wrong_object_or_tool"
    WRONG_POSITION_OR_ORIENTATION = "wrong_position_or_orientation"
    INCOMPLETE_STEP = "incomplete_step"
    UNNECESSARY_OR_REPEATED = "unnecessary_or_repeated"
    CORRECTION = "correction"


class Correctness(str, Enum):
    UNKNOWN = "unknown"
    CORRECT = "correct"
    MISTAKE = "mistake"
    CORRECTION = "correction"


ACTION_LABELS = tuple(action.value for action in Action)
ERROR_LABELS = tuple(error.value for error in ErrorType)


@dataclass(frozen=True)
class MappedAction:
    action: Action
    object_name: str | None = None
    ambiguous: bool = False


IKEA_ACTION_LABELS = (
    "align leg",
    "align side panel",
    "attach back panel",
    "attach side panel",
    "attach shelf",
    "flip shelf",
    "flip table",
    "flip table top",
    "insert pin",
    "lay down back panel",
    "lay down bottom panel",
    "lay down front panel",
    "lay down leg",
    "lay down shelf",
    "lay down side panel",
    "lay down table top",
    "pick up back panel",
    "pick up bottom panel",
    "pick up front panel",
    "pick up leg",
    "pick up pin",
    "pick up shelf",
    "pick up side panel",
    "pick up table top",
    "position drawer",
    "push table",
    "push table top",
    "rotate table",
    "slide bottom panel",
    "spin leg",
    "tighten leg",
)


_VERB_ACTIONS = {
    "align": Action.ALIGN_POSITION,
    "approach": Action.MOVE_APPROACH,
    "assemble": Action.ATTACH_ASSEMBLE,
    "attach": Action.ATTACH_ASSEMBLE,
    "browse": Action.INSPECT,
    "check": Action.INSPECT,
    "detach": Action.DETACH_REMOVE_PULL,
    "disassemble": Action.DETACH_REMOVE_PULL,
    "fit": Action.INSERT_PLUG_FIT,
    "flip": Action.ROTATE_FLIP,
    "grasp": Action.PICK_GRASP,
    "hold": Action.HOLD,
    "insert": Action.INSERT_PLUG_FIT,
    "lay down": Action.PLACE_PUT,
    "loosen": Action.LOOSEN_UNSCREW,
    "move": Action.MOVE_APPROACH,
    "pick up": Action.PICK_GRASP,
    "place": Action.PLACE_PUT,
    "plug": Action.INSERT_PLUG_FIT,
    "position": Action.ALIGN_POSITION,
    "pull": Action.DETACH_REMOVE_PULL,
    "push": Action.SLIDE_PUSH,
    "put": Action.PLACE_PUT,
    "remove": Action.DETACH_REMOVE_PULL,
    "rotate": Action.ROTATE_FLIP,
    "screw": Action.TIGHTEN_SCREW,
    "slide": Action.SLIDE_PUSH,
    "spin": Action.ROTATE_FLIP,
    "take": Action.PICK_GRASP,
    "tighten": Action.TIGHTEN_SCREW,
    "unscrew": Action.LOOSEN_UNSCREW,
}


def normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().replace("_", " ").split())


def map_action_label(label: str) -> MappedAction:
    normalized = normalize_text(label)
    if normalized in {"na", "no annotation", "background", "idle"}:
        return MappedAction(Action.IDLE_OTHER)
    if normalized in {"other", "other/unavailable", "unavailable"}:
        return MappedAction(Action.IDLE_OTHER, ambiguous=True)
    if normalized.startswith("attempt to "):
        normalized = normalized[len("attempt to ") :]

    for verb in sorted(_VERB_ACTIONS, key=len, reverse=True):
        if normalized == verb or normalized.startswith(f"{verb} "):
            object_name = normalized[len(verb) :].strip() or None
            return MappedAction(_VERB_ACTIONS[verb], object_name)
    raise ValueError(f"unmapped action label: {label!r}")


def map_assembly_action(verb: str, object_name: str | None = None) -> MappedAction:
    """Map an Assembly101 verb/object pair while preserving the noun."""
    normalized_verb = normalize_text(verb)
    if normalized_verb == "attempt to screw":
        normalized_verb = "screw"
    if normalized_verb not in _VERB_ACTIONS:
        raise ValueError(f"unmapped Assembly101 verb: {verb!r}")
    return MappedAction(_VERB_ACTIONS[normalized_verb], normalize_text(object_name) if object_name else None)


_MISTAKE_REMARKS = {
    "wrong order": ErrorType.WRONG_ORDER,
    "worng order": ErrorType.WRONG_ORDER,
    "previous one is mistake": ErrorType.WRONG_ORDER,
    "previous one is a mistake": ErrorType.WRONG_ORDER,
    "previous is a mistake": ErrorType.WRONG_ORDER,
    "previous one was mistake": ErrorType.WRONG_ORDER,
    "shouldn't have happened": ErrorType.UNNECESSARY_OR_REPEATED,
    "shouln't have happened": ErrorType.UNNECESSARY_OR_REPEATED,
    "should not have happened": ErrorType.UNNECESSARY_OR_REPEATED,
    "wrong position": ErrorType.WRONG_POSITION_OR_ORIENTATION,
}


def map_mistake_remark(label: str, remark: str) -> ErrorType | None:
    correctness = normalize_text(label)
    normalized_remark = normalize_text(remark)
    if correctness == Correctness.CORRECTION.value:
        return ErrorType.CORRECTION
    if correctness == Correctness.CORRECT.value:
        return ErrorType.NONE
    if correctness != Correctness.MISTAKE.value:
        raise ValueError(f"unknown correctness label: {label!r}")
    if normalized_remark not in _MISTAKE_REMARKS:
        raise ValueError(f"unmapped mistake remark: {remark!r}")
    return _MISTAKE_REMARKS[normalized_remark]
