# Design Notes and Trade-offs

## Architecture
- `src/attendance.py`: settings, synthetic data, schema validation, aggregation, statistics, and baseline model.
- `src/main.py`: command-line interface and controlled error reporting.
- `config/settings.json`: tunable values outside application code.
- `tests/`: deterministic unit and edge-case checks.
- `.github/workflows/tests.yml`: automated test execution on pushes and pull requests.

## Processing flow
1. Load validated settings.
2. Read a supplied CSV, use an existing configured CSV, or generate 45,000 synthetic records.
3. Validate required columns, nulls, statuses, dates, and unique record identifiers.
4. Aggregate student-level attendance using vectorized pandas operations.
5. Calculate descriptive statistics with NumPy/SciPy.
6. Train an educational scikit-learn logistic-regression baseline when the data supports it.
7. Export CSV/JSON reports and elapsed-time metrics.

## Trade-offs
| Decision | Benefit | Limitation |
|---|---|---|
| CSV storage | Portable, easy to inspect | Not suitable for concurrent production writes |
| Synthetic dataset | Safe, repeatable benchmark | Does not capture real-world bias or behavior |
| `Late` counts as attended | Simple and explicit policy | Institutions may require partial credit |
| Logistic regression | Lightweight and explainable baseline | May not capture nonlinear patterns |
| Local CLI | Easy one-command execution | A web portal needs authentication, database, and deployment |

## Security review
- No secrets or credentials are required.
- Input is validated before analysis.
- Duplicate IDs and unknown status values are rejected.
- Avoid committing real student data; use synthetic data in public repositories.
- Apply least-privilege access, encryption, retention rules, and audit logging before handling real student records.
- Model outputs must not be used as the sole basis for student discipline or academic decisions.
