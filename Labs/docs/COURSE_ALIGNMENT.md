# Course Consistency First

**Normative requirement from the instructor, 29 November 2026.** The lab must speak the same language as the course. A student moving from handout to slides to notebook to lab must encounter the same terminology, mathematical symbols and subscripts, definitions, objective functions, normalisation, units, and meaning of each parameter. Do not invent a competing convention for convenience of implementation.

## Source of truth and gate

Use the current reviewed course repository commit, not a remembered conversation. Read root `CLAUDE.md` for conventions, the lesson's handout for mathematics, slide source and speaker notes for exposition, notebooks and data modules for computational evidence, commentary for intuitions and misconceptions, quiz for self-checks, and exercises for constraints. Record the source paths, sections/cells and commit in the handoff. When sources disagree, record the discrepancy and ask the instructor to approve a resolution; do not silently reconcile conflicting course material.

For every experiment, record an alignment matrix: learning objective, exact course term, mathematical symbol and definition, units, course source, notebook preset/checkpoint, live versus precomputed mechanism, and any documented departure. A new experiment cannot be accepted until that matrix has been reviewed and the notebook-equivalence tests pass. Code may use private implementation names; displayed symbols must match the course. If a toy example has a different normalisation, explain it explicitly.

## L03 alignment matrix (v0.3)

Course `main` observed at **016c29915ef4572b50555f2d10970572012336b7**, the approved C-5 handoff head. `housing_data.py` Git blob: **5c169bcb3c6c255d89b52ef6d76a6760571279cd**. The report, handout §§6.1–6.3, notebook guide, root shared notation and relevant source/output cells of all three notebooks were consulted. This is a targeted alignment review, not a fresh line-by-line audit of every slide and note.

| Experiment | Course terminology and symbols | Source and reference experiment | Units / execution |
|---|---|---|---|
| Polynomial | polynomial degree; root mean squared error (RMSE); ordinary least squares (OLS); standardised polynomial powers; largest absolute coefficient; `Ridge(alpha=...)`; mathematical λ = `alpha`/(2m) | `02_polynomial_and_overfitting.ipynb` cells 4, 12, 14; `03_ridge_and_lasso.ipynb` cells 5 and 7; handout §§5.2, 6.1, 6.4 | Outdoor temperature °C, daily consumption and RMSE kWh; live QR fit; 30 observations (notebook `n = 30`, seed 42), noise standard deviation 22 kWh, and m = 21. Seed 42 dataset sizes 30–300 use the notebook's generator and split. Other seeds remain labelled illustrative JS samples. |
| Gradient | slope w, intercept b, learning rate α, cost J, curvatures c_max and c_min, condition number κ; stability limit 2/c_max | `01_linear_regression_from_scratch.ipynb` cells 14, 16, 18–21; handout §§3.2, 4.3–4.4 | Area m², price €, cost €²; live batch gradient descent; raw-area notebook α=8e−5, 4,000 steps, 450 training rows. |
| Geometry | Ridge charges squared coefficients; Lasso charges absolute values; disc and diamond; penalty λ; unpenalised least-squares solution w* | handout §§6.1–6.3; C-5 handoff §6.2 | Synthetic two-dimensional quadratic, not the housing data. Live solution, Ridge stationarity (H+2λI)w=Hw*. |
| Regularisation paths | `Ridge(alpha=...)`, `Lasso(alpha=...)`; mathematical λ derived; feature names `area_sqm`, `bedrooms`, `bathrooms`, `age_years`, `distance_km`, `garage` | `03_ridge_and_lasso.ipynb` cells 9, 11; handout §§6.1–6.5 | Fit and display in euros, coefficients per scaled feature unit. Precomputed exact fits on explicit separate alpha grids; no interpolation. Lasso presets 1,000 / 10,000 / 20,000 / 40,000; exact retained feature sets. |
| Multicollinearity | ordinary least squares; `area_sqm`, `area_sqft`; `Ridge(alpha=10)`; combined contribution; standard deviation (SD) | `03_ridge_and_lasso.ipynb` cells 14, 16, 17; handout §7.3 | Four splits 0–3, plus seed 42 notebook raw OLS example. Charts in € per scaled unit. Raw table in €/m² and €/ft²; combined raw contribution w₁ + 10.7639w₂ in €/m². |

## Approved mathematical conventions

- α: learning rate, never a penalty symbol. `alpha`: estimator argument in code type when possible.
- J = SSE/(2m), with m the number of training rows, SSE the sum of squared errors.
- Ridge: J + λ‖w‖², `alpha = 2mλ`. Lasso: J + λ‖w‖₁, `alpha = λ` in the same target units. Do not penalise the intercept. Centre training data for the closed form or exclude the intercept from the penalty matrix.
- Logistic regression with mean log loss and squared L2 penalty: λ = 1/(2mC) under the unweighted objective in the course. SVM with summed hinge: λ = 1/(2C); mean hinge: λ = 1/(2mC). Always specify the objective. Never assert a universal numerical equality C = 1/λ.
- Experiments quote the actual estimator argument. Preserve the course headline: `Ridge(alpha=0.01)` reduces the largest coefficient from approximately 3.1 billion to 365. The mathematical value at m=21 is 0.01/42.
- Units matter: Lasso `alpha` is divided by 1000 when changing target units from euros to kEUR; Ridge `alpha` is unchanged. v0.3 uses euros for the housing paths and raw coefficients, as the course does.
- A graph that uses extra data or a toy loss must say so. If the student views a test score to learn about generalisation, explicitly state it is not an unbiased model-selection protocol (L05).

## Before the next lesson

Review the alignment matrix against the lesson's current handout, notes, notebook, commentary, quiz and exercises; test the lesson's characteristic number or misconception. A changed lesson source triggers validation and a review of its lab. Do not start L04 until the common framework and L03 acceptance gate are complete.

## LAB-003 integration check

The import used course sources in the development branch at
`aa9a94ce6d2b78bc023e58906aa34cb014632636`. The Lesson 3 handout, slides
and notes, notebooks and their outputs, commentary, concepts index, quiz and
exercise inform the [independent review](../03_regression/review.md). See the
[integration handoff](HANDOFF.md) for the numerical evidence and notation review
item. The matrix above records the original v0.3 alignment baseline.
