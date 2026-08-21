from sop_benchmark.datasets.assembly101 import audit_mistake_directory


def test_assembly101_audit_reports_invalid_rows():
    result = audit_mistake_directory("tests/fixtures/assembly101")
    assert result["files"] == 1
    assert result["rows"] == 3
    assert result["converted_rows"] == 3
    assert result["issues"] == []

