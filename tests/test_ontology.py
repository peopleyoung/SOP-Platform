from sop_benchmark.ontology import (
    IKEA_ACTION_LABELS,
    Action,
    ErrorType,
    map_action_label,
    map_mistake_remark,
)


def test_ikea_action_families_are_explicit():
    assert len(IKEA_ACTION_LABELS) == 31
    assert all(map_action_label(label) for label in IKEA_ACTION_LABELS)
    assert map_action_label("insert pin").action is Action.INSERT_PLUG_FIT
    assert map_action_label("tighten leg").action is Action.TIGHTEN_SCREW
    assert map_action_label("No Annotation").action is Action.IDLE_OTHER
    assert map_action_label("Other").ambiguous is True


def test_assembly_mistake_remarks_map_without_inference():
    assert map_mistake_remark("mistake", "wrong order") is ErrorType.WRONG_ORDER
    assert map_mistake_remark("mistake", "wrong position") is ErrorType.WRONG_POSITION_OR_ORIENTATION
    assert map_mistake_remark("mistake", "shouldn't have happened") is ErrorType.UNNECESSARY_OR_REPEATED
    assert map_mistake_remark("correction", "") is ErrorType.CORRECTION
