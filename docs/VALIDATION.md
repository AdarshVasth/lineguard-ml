# Validation — 7 December 2026

Performed locally using Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, Streamlit 1.68.0 and pytest 9.2.0. Full installed environment is in `requirements-tested.txt`.

- `python -m pytest -q`: **12 passed**.
- `python evaluate.py`: actual RANSAC and OLS fitting on 100 contaminated training measurements, predictions on 60 separate clean test measurements; all five artifacts saved.
- `python -m pip check`: no broken requirements.
- `python -m compileall -q model.py app.py evaluate.py tests`: passed.
- Streamlit loopback `/_stcore/health`: HTTP 200 with body `ok`, port 8537. Test process terminated afterward.

Tests verify the exact arrays reaching RANSAC, separate partition IDs, rejection of truth metadata from the fit schema, known-line recovery, prediction response to changed targets, equality of the final robust estimator with an independent OLS refit on its consensus, audit row alignment, deterministic fitting, recomputed MAE, input validation, custom CSV handling, copied training inputs and absence of prediction clipping.

AppTest executes the default demo, changes the pixel reading, verifies the extrapolation warning, switches to custom CSV, then supplies invalid data and checks the error path without app exceptions. No manual browser visual audit, real-world instrument validation or public deployment was performed.
