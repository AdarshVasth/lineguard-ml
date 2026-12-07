# LineGuard ML

A local **robust regression lab** for fictional pixel-to-millimetre calibration. Fit a RANSAC line and an ordinary least-squares line to the same measurements, inspect their disagreement, review the learned consensus and try a small pasted CSV.

This adds outlier-resistant parameter estimation to the portfolio. It is not a validated measuring instrument, automated data-cleaning decision or real equipment calibration service.

## Run locally

Python 3.12 recommended; verified on 3.12.16. No API keys, GPU, model downloads or paid services are required. Installation needs internet; fitting and inference then run locally on CPU.

```bash
git clone https://github.com/AdarshVasth/lineguard-ml.git
cd lineguard-ml
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. Change the pixel slider, compare the two estimates, inspect the scatter chart and fitted lines, and download the row-level audit. Select **Paste CSV** to fit another anonymous example. Stop with Ctrl+C.

`requirements-tested.txt` pins the tested environment; `requirements.txt` gives broader compatible ranges. Models are trained in memory and cached by measurement CSV; no serialized model is loaded and no external inference service is contacted. Custom tables remain in the local process cache until restart. No supplied point is deleted or rewritten.

```bash
python -m pytest -q
python evaluate.py
python -m pip check
```

The evaluator overwrites five named generated artifacts in `data/`.

## Custom CSV

Supply exactly `pixels,mm` in that order, 6–200 rows and at most 15,000 characters. Pixel values must be finite in [0,1000], target values finite in [-200,500], with a pixel span of at least 10. For example:

```csv
pixels,mm
0,2
100,10
200,18
300,26
400,60
500,42
```

The UI fits both models after valid edits, shows an error for invalid input, and warns when the slider is outside the supplied training range. Custom fits have **no independent validation set**, so the built-in benchmark is hidden in custom mode. Estimates are not clipped: an arbitrary custom line can predict negative millimetres. Numeric bounds do not establish physical correctness or statistical support.

## Actual learning and architecture

RANSAC repeatedly samples a minimal two-point subset, fits a line, evaluates its consensus under a fixed 1.5 mm absolute-residual threshold and finally refits on the selected consensus. Ordinary least squares fits every supplied point. Both learn slope and intercept from the supplied target values; the generator's true formula and offset flags are not passed to either fit.

| Setting | Value |
|---|---|
| RANSAC base estimator | LinearRegression with intercept |
| Minimum sample | 2 points |
| Residual threshold | 1.5 mm, fixed before evaluation |
| Maximum trials | 100 |
| Stop probability | 0.99 |
| Random seed | 17 |
| Loss | scikit-learn default absolute error |

The stopping probability controls the sampling procedure. It is **not** a predictive confidence level. The consensus mask belongs to model selection and may differ from thresholding residuals after the final refit. The audit therefore shows both `consensus_inlier` and `final_absolute_residual` separately. Neither is proof that a measurement is wrong.

| File | Responsibility |
|---|---|
| `model.py` | Original simulator, CSV/schema validation, actual model fitting, predictions and audits |
| `app.py` | Data mode, interactive estimates, charts, equations and downloads |
| `evaluate.py` | Reproducible fitting and independent clean-test evaluation |
| `tests/` | Fit-input spies, known-line behavior, consensus refit, target sensitivity, parsing and UI checks |
| `data/` | Measurements, separate simulation metadata, row audits and full metrics |
| `docs/LEARNING_GUIDE.md` | Student learning steps and interview discussion |
| `docs/VALIDATION.md` | Exact checks performed |

## Measured synthetic result

Actual fitting and inference on 7 December 2026, scikit-learn 1.9.1:

| Quantity | RANSAC | Ordinary least squares |
|---|---:|---:|
| Clean-test MAE (mm) | **0.3116** | **4.3854** |
| Learned slope (mm/pixel) | 0.079976 | 0.076732 |
| Learned intercept (mm) | 2.071241 | 7.998465 |

Training uses 100 rows, 20 with injected positive offsets, seed 17. RANSAC selected 80 consensus inliers. Test uses 60 independent **clean** measurements, seed 10017. No test points enter either fit. Offset flags and clean training values are stored separately for inspection and are never consumed by the fit function.

This assesses recovery of the clean process from contaminated training measurements. It does not measure performance on corrupted future readings. One fixed train/test pair and a deliberately large-offset contamination pattern are reported, with no confidence intervals or general superiority claim. Choosing a threshold after looking at these results requires a fresh final test set.

## Data provenance

All data is generated by this repository and distributed under the included MIT license. No real calibration readings, customer records, images or third-party datasets are used.

For each partition, pixels are uniform on [20,980]. The clean target is `2 + 0.08*pixels + Normal(0,0.4)`. Choose the specified number of training rows uniformly without replacement and add independent Uniform(15,35) mm offsets. The clean test has zero injected offsets. CSV values are rounded to eight decimals; fitting and reported JSON metrics use full precision.

## Limitations

- Assumes a single line and a useful consensus. Nonlinearity, multiple legitimate lines, leverage points, high contamination or changing noise can defeat RANSAC.
- The 1.5 mm threshold and the simulation's large positive offsets make this example favorable. Appropriate real thresholds require measurement-domain knowledge and separate validation.
- RANSAC is stochastic consensus estimation, not a perfect outlier detector. An apparently rejected point could be valid, and a selected point could be wrong.
- No uncertainty interval, error guarantee, physical unit verification, image measurement, camera control or automatic data removal is implemented.
- The UI only fits a supplied numeric table. It does not extract pixel distances from photographs.
- No public deployment, manual browser rendering audit, real-world validation or production security review was performed.

Official APIs checked on 7 December 2026:

- [RANSACRegressor: estimator, threshold, consensus and final refit](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RANSACRegressor.html)
- [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)

Start with [the learning guide](docs/LEARNING_GUIDE.md). Dependencies retain their own licenses.
