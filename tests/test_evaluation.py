import shutil
from pathlib import Path

from sop_benchmark.evaluation import evaluate_directories
from sop_benchmark.io import read_jsonl, write_jsonl
from sop_benchmark.schema import ActionRecord, ErrorRecord


def test_evaluation_writes_metrics_and_html_report():
    root = Path("tests/.runtime/evaluation")
    if root.exists():
        shutil.rmtree(root)
    predictions = root / "predictions"
    reports = root / "reports"
    actions = [
        ActionRecord.from_dict(row) for _, row in read_jsonl("tests/fixtures/normalized/actions.jsonl")
    ]
    errors = [
        ErrorRecord.from_dict(row) for _, row in read_jsonl("tests/fixtures/normalized/errors.jsonl")
    ]
    write_jsonl(
        predictions / "actions.jsonl",
        (
            {
                **record.to_dict(),
                "event_id": f"prediction:{record.event_id}",
            }
            for record in actions
        ),
    )
    write_jsonl(
        predictions / "errors.jsonl",
        (
            {
                **record.to_dict(),
                "error_id": f"prediction:{record.error_id}",
                "detected_at_frame": record.start_frame,
                "action_event_ids": [f"prediction:{value}" for value in record.action_event_ids],
            }
            for record in errors
        ),
    )
    metrics = evaluate_directories("tests/fixtures/normalized", predictions, reports)
    assert metrics["action"]["micro_f1"] == 1.0
    assert metrics["errors"]["per_class"]["wrong_order"]["f1"] == 1.0
    assert metrics["errors"]["per_class"]["omitted_step"]["status"] == "not_measured"
    assert (reports / "metrics.json").is_file()
    assert "SOP benchmark report" in (reports / "index.html").read_text(encoding="utf-8")
    shutil.rmtree(root)

