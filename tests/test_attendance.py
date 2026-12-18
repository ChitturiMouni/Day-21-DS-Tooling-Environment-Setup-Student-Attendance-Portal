import pandas as pd
import pytest
from src.attendance import (
    DataValidationError, generate_attendance_records, validate_attendance_data,
    analyze_attendance, train_risk_baseline
)


def test_generates_requested_record_count():
    df = generate_attendance_records(45000, seed=21)
    assert len(df) == 45000
    assert df["record_id"].is_unique


def test_generation_is_reproducible():
    pd.testing.assert_frame_equal(generate_attendance_records(100, 7), generate_attendance_records(100, 7))


def test_rejects_missing_column():
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_attendance_data(pd.DataFrame({"record_id": [1]}))


def test_rejects_duplicate_record_id():
    df = generate_attendance_records(20)
    df.loc[1, "record_id"] = df.loc[0, "record_id"]
    with pytest.raises(DataValidationError, match="unique"):
        validate_attendance_data(df)


def test_rejects_invalid_status():
    df = generate_attendance_records(20)
    df.loc[0, "status"] = "Unknown"
    with pytest.raises(DataValidationError, match="Invalid status"):
        validate_attendance_data(df)


def test_rejects_missing_values():
    df = generate_attendance_records(20)
    df.loc[0, "student_id"] = None
    with pytest.raises(DataValidationError, match="missing"):
        validate_attendance_data(df)


def test_attendance_metrics_are_bounded():
    df = generate_attendance_records(500)
    summary, report = analyze_attendance(df, threshold=75)
    assert summary["attendance_percentage"].between(0, 100).all()
    assert report["total_records"] == 500
    assert report["unique_students"] == summary["student_id"].nunique()


def test_threshold_validation():
    with pytest.raises(ValueError):
        analyze_attendance(generate_attendance_records(10), threshold=101)


def test_model_returns_valid_status():
    df = generate_attendance_records(3000)
    summary, _ = analyze_attendance(df)
    result = train_risk_baseline(summary)
    assert result["status"] in {"completed", "skipped"}
