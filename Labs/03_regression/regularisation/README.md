# TAI Lab 03 — Ridge & Lasso Explorer (v0.3)

Open `index.html` directly. Geometry is a live two-dimensional synthetic quadratic. The common mathematical objective uses J + λ‖w‖₂² (Ridge) or J + λ‖w‖₁ (Lasso); Ridge stationarity uses H+2λI. Paths and multicollinearity select precomputed fits, with separate estimator `alpha` grids and no interpolation. Housing fits and charts use euros, as in Notebook 03. `Ridge(alpha=2mλ)`, `Lasso(alpha=λ)` with unchanged target units. For Lasso, the equivalent alpha in kEUR is one thousandth of the value in EUR. Intercepts are unpenalised. Feature scaling is training-only.

The course generator is imported directly, not transcribed. Notebook preset m=450; Lasso alpha 1000, 10000, 20000, 40000; multicollinearity Ridge alpha 10. Raw-unit OLS table follows Notebook 03's combined area calculation; charts remain per standardised feature unit.

Development: run `python build_reference.py` inside `tai_course` with the course checkout available; `TAI_COURSE_ROOT` can point at a separate checkout. Then run `python Labs/scripts/build_all.py` from the repository root, and `python Labs/tests/run_all.py` and `python Labs/tests/test_course_equivalence.py --require-notebooks`. See `docs/NUMERICAL_VALIDATION.md` for actual environment and open gates.
