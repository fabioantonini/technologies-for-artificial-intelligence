# TAI Interactive Learning Lab — L03 Gradient Descent Explorer

Open `index.html` in a modern browser. No server, network, or runtime dependency. English UI. Source: `Lessons/03_regression/Notebooks/01_linear_regression_from_scratch.ipynb`, sections 3–6, and `housing_data.py` in the TAI repository. The Python builder imports the course generator directly and reproduces the notebook and 75/25 split (seed 42). The single-feature least-squares fit is not the six-feature generating model.

## Experiments
- Notebook preset: raw area, learning rate 8e-5, zero initial parameters. Run to 4,000 reproduces the notebook checkpoint. The stability boundary is 2/c_max and κ = c_max/c_min.
- Standardised: training-only z-score, learning rate 0.1.
- Oscillation: standardised area, learning rate 1.8.
- Divergence: raw area, learning rate 2e-4; safety cutoff on parameter magnitude.
- Edit starting slope and intercept, step, run, pause and reset. The contour plot uses exact quadratic level sets, not a sampled approximation. Axis scales differ; geometric angles are not preserved. Residuals are displayed for every eighth training observation for readability. Cost and RMSE use all training rows. The held-out observations are visual only.

## Build and verification
`python build_reference.py` (NumPy and scikit-learn required for development only), then `node test.js`. The reference data contains independent Python gradient descent checkpoints and scikit-learn optima. 81 comparisons passed, maximum relative error (denominator max(1, abs(reference))) 3.52e-13. Browser smoke test using Chromium/Playwright with authored HTML loaded via set_content: step 100, standardisation, divergence safety stop, no script errors, responsive width at 390 px. Local file navigation in the testing environment was blocked by its browser policy; direct file opening on the user's machine has not been tested. No repository changes.

To rebuild HTML after changes, run `python Labs/scripts/build_all.py` from the repository root.
