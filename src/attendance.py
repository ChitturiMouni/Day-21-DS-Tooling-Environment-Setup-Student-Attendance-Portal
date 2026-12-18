"""Core attendance data generation, validation, and analysis."""
from __future__ import annotations

from pathlib import Path
import json
import logging
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = {"record_id", "student_id", "attendance_date", "status", "class_section"}
ALLOWED_STATUSES = {"Present", "Absent", "Late"}


class DataValidationError(ValueError):
    """Raised when attendance input violates the documented schema."""


def load_settings(path: str | Path = "config/settings.json") -> dict:
    path = Path(path)
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to load settings from {path}: {exc}") from exc
    required = {"record_count", "random_seed", "attendance_threshold", "input_path", "output_dir", "test_size"}
    missing = required - settings.keys()
    if missing:
        raise RuntimeError(f"Settings missing keys: {sorted(missing)}")
    if int(settings["record_count"]) < 1:
        raise RuntimeError("record_count must be positive")
    if not 0 <= float(settings["attendance_threshold"]) <= 100:
        raise RuntimeError("attendance_threshold must be between 0 and 100")
    if not 0.1 <= float(settings["test_size"]) <= 0.5:
        raise RuntimeError("test_size must be between 0.1 and 0.5")
    return settings


def generate_attendance_records(n_records: int = 45000, seed: int = 21) -> pd.DataFrame:
    """Create deterministic synthetic attendance events."""
    if not isinstance(n_records, int) or n_records < 1:
        raise ValueError("n_records must be a positive integer")
    rng = np.random.default_rng(seed)
    n_students = max(100, min(1500, n_records // 10))
    student_ids = rng.integers(10001, 10001 + n_students, size=n_records)
    dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 180, size=n_records), unit="D")
    # Student-level attendance propensity creates useful variation.
    propensity = rng.beta(8, 2, size=n_students)
    indices = student_ids - 10001
    p_present = propensity[indices]
    draws = rng.random(n_records)
    status = np.where(draws < p_present * 0.88, "Present",
             np.where(draws < p_present * 0.88 + 0.08, "Late", "Absent"))
    return pd.DataFrame({
        "record_id": np.arange(1, n_records + 1, dtype=np.int64),
        "student_id": student_ids,
        "attendance_date": dates.strftime("%Y-%m-%d"),
        "status": status,
        "class_section": rng.choice(["A", "B", "C", "D"], size=n_records),
        "subject": rng.choice(["Mathematics", "Science", "English", "Computing"], size=n_records)
    })


def validate_attendance_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema and values; return a defensive copy with normalized dates."""
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input must be a pandas DataFrame")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise DataValidationError("Attendance dataset is empty")
    result = df.copy()
    for col in REQUIRED_COLUMNS:
        if result[col].isna().any():
            raise DataValidationError(f"Column '{col}' contains missing values")
    if result["record_id"].duplicated().any():
        raise DataValidationError("record_id values must be unique")
    result["status"] = result["status"].astype(str).str.strip().str.title()
    invalid = set(result["status"].unique()) - ALLOWED_STATUSES
    if invalid:
        raise DataValidationError(f"Invalid status values: {sorted(invalid)}")
    try:
        result["attendance_date"] = pd.to_datetime(result["attendance_date"], errors="raise")
    except (ValueError, TypeError) as exc:
        raise DataValidationError("attendance_date must contain valid dates") from exc
    return result


def load_attendance_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")
    try:
        return validate_attendance_data(pd.read_csv(path))
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("Input CSV is empty") from exc


def analyze_attendance(df: pd.DataFrame, threshold: float = 75.0) -> tuple[pd.DataFrame, dict]:
    """Return student-level metrics and aggregate report."""
    if not 0 <= float(threshold) <= 100:
        raise ValueError("threshold must be between 0 and 100")
    clean = validate_attendance_data(df)
    clean["attended"] = clean["status"].isin(["Present", "Late"]).astype("int8")
    summary = (clean.groupby("student_id", as_index=False)
               .agg(total_classes=("record_id", "count"),
                    attended_classes=("attended", "sum"),
                    late_classes=("status", lambda s: int((s == "Late").sum())),
                    absent_classes=("status", lambda s: int((s == "Absent").sum()))))
    summary["attendance_percentage"] = (
        summary["attended_classes"] / summary["total_classes"] * 100
    ).round(2)
    summary["attendance_risk"] = np.where(summary["attendance_percentage"] < threshold, "At Risk", "On Track")
    percentages = summary["attendance_percentage"].to_numpy(dtype=float)
    report = {
        "total_records": int(len(clean)),
        "unique_students": int(clean["student_id"].nunique()),
        "present_records": int((clean["status"] == "Present").sum()),
        "late_records": int((clean["status"] == "Late").sum()),
        "absent_records": int((clean["status"] == "Absent").sum()),
        "mean_student_attendance_pct": round(float(np.mean(percentages)), 2),
        "median_student_attendance_pct": round(float(np.median(percentages)), 2),
        "attendance_threshold_pct": float(threshold),
    }
    if len(percentages) >= 2 and np.std(percentages) > 0:
        report["attendance_std_pct"] = round(float(np.std(percentages, ddof=1)), 2)
        report["normality_shapiro_p_sample"] = round(float(stats.shapiro(percentages[:min(5000, len(percentages))]).pvalue), 6)
    else:
        report["attendance_std_pct"] = 0.0
        report["normality_shapiro_p_sample"] = None
    return summary, report


def train_risk_baseline(summary: pd.DataFrame, seed: int = 21, test_size: float = 0.25) -> dict:
    """Train an illustrative classifier to identify below-threshold attendance."""
    if len(summary) < 8 or summary["attendance_risk"].nunique() < 2:
        return {"status": "skipped", "reason": "Need at least 8 students and both risk classes."}
    features = summary[["total_classes", "attended_classes", "late_classes", "absent_classes"]]
    target = (summary["attendance_risk"] == "At Risk").astype(int)
    counts = target.value_counts()
    if counts.min() < 2:
        return {"status": "skipped", "reason": "Not enough examples in each class for a stratified split."}
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=seed, stratify=target
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "status": "completed",
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "test_samples": int(len(y_test)),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0)
    }


def run_pipeline(input_path: str | Path | None = None, settings_path: str | Path = "config/settings.json") -> dict:
    settings = load_settings(settings_path)
    threshold = float(__import__("os").environ.get("ATTENDANCE_THRESHOLD", settings["attendance_threshold"]))
    start = time.perf_counter()
    if input_path:
        data = load_attendance_csv(input_path)
        source = str(input_path)
    else:
        default_input = Path(settings["input_path"])
        if default_input.is_file():
            data = load_attendance_csv(default_input)
            source = str(default_input)
        else:
            data = generate_attendance_records(int(settings["record_count"]), int(settings["random_seed"]))
            data = validate_attendance_data(data)
            default_input.parent.mkdir(parents=True, exist_ok=True)
            data.to_csv(default_input, index=False)
            source = "synthetic"
    summary, report = analyze_attendance(data, threshold)
    model_result = train_risk_baseline(summary, int(settings["random_seed"]), float(settings["test_size"]))
    elapsed = time.perf_counter() - start
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "student_summary.csv", index=False)
    (output_dir / "attendance_report.json").write_text(
        json.dumps({"source": source, **report, "model": model_result}, indent=2), encoding="utf-8"
    )
    performance = {
        "records_processed": int(len(data)),
        "elapsed_seconds": round(elapsed, 4),
        "records_per_second": round(len(data) / elapsed, 2) if elapsed else None,
        "python_note": "Measured on the machine running this command; timings vary by hardware."
    }
    (output_dir / "performance.json").write_text(json.dumps(performance, indent=2), encoding="utf-8")
    LOGGER.info("Processed %s records in %.4f seconds", len(data), elapsed)
    return {"report": report, "model": model_result, "performance": performance, "output_dir": str(output_dir)}
