import shutil
import sqlite3
from pathlib import Path

import pytest

from sop_benchmark.datasets.ikea_asm import convert_sqlite
from sop_benchmark.validation import validate_directory


@pytest.fixture
def ikea_fixture():
    root = Path("tests/.runtime/ikea")
    if root.exists():
        shutil.rmtree(root)
    index = root / "indexing_files"
    index.mkdir(parents=True)
    (index / "atomic_action_list.txt").write_text("tighten leg\ninsert pin\n", encoding="utf-8")
    (index / "action_object_relation_list.txt").write_text("11 7\n9 23\n", encoding="utf-8")
    (index / "train_cross_env.txt").write_text("Chair/seq1\n", encoding="utf-8")
    (index / "test_cross_env.txt").write_text("", encoding="utf-8")
    db = sqlite3.connect(root / "ikea_annotation_db_full")
    db.execute(
        "CREATE TABLE videos (id INTEGER, annotated INTEGER, camera TEXT, video_path TEXT, nframes INTEGER, fps REAL)"
    )
    db.execute(
        "CREATE TABLE annotations (video_id INTEGER, atomic_action_id INTEGER, object_id INTEGER, starting_frame INTEGER, ending_frame INTEGER)"
    )
    db.execute(
        "INSERT INTO videos VALUES (1, 1, 'dev3', 'Chair/seq1/dev3/images', 30, 30.0)"
    )
    db.execute("INSERT INTO annotations VALUES (1, 9, 23, 2, 10)")
    db.commit()
    db.close()
    yield root
    shutil.rmtree(root)


def test_ikea_converter_uses_action_object_relation(ikea_fixture):
    output = ikea_fixture / "normalized"
    sequences, actions = convert_sqlite(ikea_fixture, output)
    assert sequences[0].split == "train"
    assert actions[0].action == "insert_plug_fit"
    assert actions[0].object == "pin"
    assert actions[0].source["source_class_id"] == 1
    assert validate_directory(output) == []

