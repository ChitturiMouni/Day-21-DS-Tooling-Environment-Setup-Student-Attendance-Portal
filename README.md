# Day 21 – Student Attendance Portal (DS Tooling Environment Setup)

A production-minded starter project that validates, analyzes, and reports student attendance records using **pandas, NumPy, SciPy, and scikit-learn**. It generates a reproducible synthetic dataset of 45,000 attendance records, measures processing time, and exports summary and model outputs.

## Features
- Reproducible 45,000-row synthetic attendance dataset.
- Input/schema checks, missing-value handling, duplicate detection, and safe CSV loading.
- Attendance percentage and student-level summaries.
- SciPy statistical summary and scikit-learn attendance-risk classification baseline.
- Configuration stored in `config/settings.json` (not hard-coded in application logic).
- Logging, clear validation errors, tests, edge-case coverage, and GitHub Actions.
- One-command setup and run; benchmark timing is written to `outputs/performance.json`.

## Requirements
- Python 3.10+
- pip

## One-command run

### Windows PowerShell
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.main
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.main
```

The app creates `data/attendance.csv` (45,000 records) when no input file is supplied and writes:
- `outputs/student_summary.csv`
- `outputs/attendance_report.json`
- `outputs/performance.json`

To process an existing CSV:
```bash
python -m src.main --input data/your_attendance.csv
```

## Input CSV schema
Required columns:
- `record_id`: unique attendance event identifier
- `student_id`: student identifier
- `attendance_date`: date in YYYY-MM-DD format
- `status`: `Present`, `Absent`, or `Late`
- `class_section`: class/section label

Optional `subject` column is preserved. Invalid statuses, missing required fields, duplicate record IDs, and unparseable dates are rejected with actionable messages.

## Run tests
```bash
python -m pytest -q
```

## Configuration
Edit `config/settings.json` to change record count, random seed, attendance threshold, input/output paths, and test split. Environment variable `ATTENDANCE_THRESHOLD` overrides the configured threshold.

## Design notes
1. Keep data generation, validation, analysis, and orchestration in separate functions.
2. Use vectorized pandas/NumPy operations instead of row-by-row loops.
3. Use a fixed random seed for reproducibility.
4. Treat `Late` as attended for the baseline attendance percentage; the policy can be changed in settings.
5. The risk model is an educational baseline, not a production decision system. Validate fairness and predictive performance before real deployment.

## Security checks
- No credentials, API keys, or personal student data are committed.
- CSV input is schema-validated; unknown status values and duplicate IDs are rejected.
- File paths are controlled by local configuration/CLI input. Do not run untrusted files or enable macros.
- Outputs contain aggregate student-level statistics; protect real attendance exports with appropriate access controls.
- Do not expose this local development server or output directory publicly without authentication and authorization.

## Performance benchmark
The application records elapsed processing time and records/second in `outputs/performance.json` for the actual machine used. Runtime depends on CPU, Python version, disk, and installed library builds; do not treat a sample time as universal.

## Trade-offs report
- Synthetic data makes the project reproducible and safe to publish, but does not represent real institutional attendance patterns.
- A scikit-learn logistic-regression baseline is interpretable and lightweight, but may underfit complex behavior.
- Treating `Late` as attended is simple; institutions may instead count it partially or separately.
- CSV is portable and easy to inspect, but a real multi-user portal should use a transactional database and role-based access control.
- The model is for demonstration only; avoid using it to penalize students without human review.

## Repository structure
```text
config/settings.json
src/attendance.py
src/main.py
tests/test_attendance.py
docs/DESIGN_AND_TRADEOFFS.md
.github/workflows/tests.yml
requirements.txt
```
