# Numerical validation — v0.3, 29 November 2026

## Standardised gradient contour geometry

After review commit `1af3369`, the static and numerical suite passed.
The offline Chromium suite passed all eight configurations. At both 390 and
1280 CSS pixels (DPR 2), with landscape zoom on and off, every standardised
contour's horizontal and vertical diameters agreed within 0.1 CSS pixel.
The browser test measures the contour vertices after the canvas axis transforms.

## LAB-004 integration evidence

Claude verified page loading and computation via `file://` with networking
blocked in Windows Chrome. Codex subsequently ran the full `file://` smoke
suite in Linux Chromium 147 with Playwright, in an offline context at 390 and
1280 CSS pixels and device pixel ratio 2. All eight configurations passed,
including homepage links and return navigation. Static checks and this run
found no external runtime dependencies. Manual keyboard, screen-reader and
200% zoom checks remain open.

All three fixtures were regenerated in `tai_course` (NumPy 1.26.4 and
scikit-learn 1.3.1) and carry the source blob and library versions. The strict
course-equivalence suite passed there, including all committed notebook
output audits. Compared with the import commit, gradient values are identical,
polynomial has 62 numeric differences (maximum scaled relative difference
3.11 × 10⁻⁹), and regularisation has 2,113 (5.40 × 10⁻⁹). The Node and static
checks passed with the regenerated fixtures.

The following sections record the original package validation.

## Provenance and environment

Course main verified remotely: `016c29915ef4572b50555f2d10970572012336b7` (C-5 corrections). Source `Lessons/03_regression/Notebooks/housing_data.py` was retrieved from the repository and copied to a temporary source tree; its Git blob hash matched `5c169bcb3c6c255d89b52ef6d76a6760571279cd` exactly. Both housing reference builders now import that actual module. The course notebook guide, handout and relevant code/output cells of all three notebooks were inspected remotely at the approved head. No course files were modified.

**Actual generation/test environment:** NumPy 2.3.5, scikit-learn 1.8.0, Node 22.16, Python 3.13, Chromium via Playwright. The course's pinned `tai_course` (NumPy 1.26.4, scikit-learn 1.3.1) is not available in this sandbox. The new fixtures are not claimed to have been regenerated in the pinned container. Claude must regenerate and check in that environment, inspect any differences (especially ill-conditioned unpenalised fits), then rerun the gates. The fixture provenance records the actual generator blob and versions.

## Automated checks actually executed

| Check | Result |
|---|---|
| Deterministic generated HTML, static local paths/runtime dependencies | PASS: three generated lab pages current; four pages and ten lesson entries; no external runtime assets or fetch/dynamic import. |
| Polynomial JavaScript QR vs reference | PASS: 96 train/test RMSE comparisons; maximum relative discrepancy 2.032e-7; tightened threshold 1e-5. Largest degree-12 coefficient 364.7 within 0.05 at `alpha=0.01`; unpenalised within 0.01% of 3,097,038,010. n=120 experiment reproduces RMSE 21.3 / 22.1 for degrees 2 / 12. |
| Gradient JavaScript vs reference | PASS: 81 checks; max scaled relative discrepancy 3.520e-13. |
| Geometry | PASS: 1,000 deterministic parameter cases, revised Ridge KKT gradient +2λw; maximum residual 1.044e-14. |
| Complementary Node assertions | PASS: 298 assertions across repeated parameter cases, not 298 distinct independent properties. Split sizes, noiseless/constant regression, gradient finite differences/monotonicity, Lasso soft threshold, Ridge shrinkage, grid reachability, training RMSE monotonicity and exact retained feature sets. |
| Independent course-source checks | PASS: all 450 training and 150 test rows equal `housing_data.py`; notebook gradient at 4,000 steps w≈2368.6125, b≈−1350.9083, J≈768409572; all seed-42 polynomial samples match fresh generator and split; nine rounded course RMSE checkpoints. |
| Housing paths | PASS: separate centred closed-form Ridge and Lasso optimality checks on every grid point; maximum Ridge absolute coefficient difference 8.731e-11 EUR; maximum Lasso KKT residual 4.380e-6 in euro-based objective; independent RMSE reconstruction, non-increasing Ridge norm, non-decreasing training RMSE. Four collinearity paths independently reconstructed; notebook exact raw OLS and Ridge(alpha=10) rounded rows, seed-42 combined area effect 2424 €/m². |
| Browser | PASS: eight configurations at 390/1280 CSS px, DPR=2, offline browser context, via `set_content` injection. New checks: coefficient headline, n=120, guided experiment, exact 4,000 iterations, stability boundary and above-boundary status, Lasso feature counts, raw OLS and Ridge preset, nonblank charts, logical/backing-store dimensions, console/page errors and overflow. |
| Direct file navigation | PASS in LAB-004: all eight real `file://` offline Chromium configurations passed, including homepage links and return navigation. The earlier v0.3 attempt was blocked by browser policy. |

`tests/test_course_equivalence.py` was run with the actual generator but without local copies of the three notebooks: its final committed-output text audit reported three explicit skips. It independently checks checkpoint values from the remote notebook outputs. Run `--require-notebooks` in the actual clone to make missing notebooks a failure. Do not treat this as full notebook execution in `tai_course`.

## Reproduction commands (development only)

```bash
# From repository root:
python Labs/scripts/build_all.py
python Labs/tests/run_all.py
# Run inside tai_course with course source files available:
python Labs/tests/test_course_equivalence.py --require-notebooks
# To regenerate: run the three 03_regression/*/build_reference.py scripts in tai_course,
# then rebuild and re-run every gate. No runtime Python/Node dependency.
# Real browser check:
python Labs/tests/browser_smoke.py
# Sandbox-only mode with system Chromium:
TAI_CHROMIUM_PATH=/usr/bin/chromium python Labs/tests/browser_smoke.py --mode injected --previews
```

## Scientific limits

- Separate `alpha` grids use actual scikit-learn argument values; plotted positive axis is log10(alpha), and OLS has a separate zero position. Fits are precomputed, no interpolation. Housing fitting and UI use euros. The Lasso target-unit conversion is explicitly secondary.
- The geometry example is a live toy quadratic with its own loss; Ridge now uses λ‖w‖². The intercept of the housing fit is not penalised. Both axis scales in geometry remain equal in data coordinates.
- Polynomial seed 42 sizes 30–300 use the course NumPy generator and split; other seeds are illustrative JavaScript samples. The known generating-curve RMSE includes the disclosed extrapolation interval −6 to 36 °C, which is not the held-out RMSE.
- A high-degree unpenalised fit is ill-conditioned; show approximately 3.1 billion rather than false exact agreement between numerical solvers. Course results are the reference, not a claim of bitwise identity across library versions.
- At α=2/c_max an error component can oscillate without shrinking; above it a nonzero unstable component grows. The 200,000 iteration cap is an operational limit, not a numerical failure.
- The student sees the test score for learning, not for unbiased model selection.

## Open gates

Pinned-container regeneration and strict committed-notebook check; ordinary browser `file://` navigation with Wi-Fi off; cross-browser keyboard, screen-reader and 200% zoom checks; visual inspection of chart labels and contrast; remaining v0.4 shared registry/framework and guided experiments. CI workflows have not been executed on GitHub. No claim of production readiness or deployment.
