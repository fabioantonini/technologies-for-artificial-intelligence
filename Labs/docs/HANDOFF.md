# LAB-003 v0.3 import handoff

## Gradient landscape follow-up

After review commit `1af3369`, the instructor flagged the elliptical appearance
of the standardised-area cost contours. The gradient explorer now uses equal
parameter ranges and a square plotting area in that mode, including when
zoomed. Refresh the gradient explorer, select Standardised area and toggle
the landscape zoom to inspect the change.

The [validation report](NUMERICAL_VALIDATION.md) records the browser measurements.
This display correction is ready for Claude Code to check.

## Current task — LAB-004

On 6 December 2026, Claude Code reviewed the Round 1 fixes at
`126a2db` and found the lab ready for instructor approval. Codex addressed
the five minor follow-up findings on polynomial attribution and wording,
the OLS readouts, gradient table formatting and validation documentation.

The [review log](../03_regression/review.md) records the findings and
point-by-point responses. The pinned course test passed for the reviewed
baseline. After the follow-up, the static and numerical suite and all eight
offline Chromium `file://` configurations passed. See the
[validation evidence](NUMERICAL_VALIDATION.md) for the fixture comparisons.

Claude Code's pre-merge check and instructor approval are pending.
Screen-reader, real browser zoom and physical phone checks remain open.

## Import baseline

**Status on 5 December 2026** · Integrated on `interactive-lab`, awaiting
Claude Code's independent review (LAB-004). Base commit
`aa9a94ce6d2b78bc023e58906aa34cb014632636`.

## Implementation

- Open [the homepage](../index.html) via `file://`. Lesson 3 contains
  Polynomial Regression Explorer, Gradient Descent Explorer, and Ridge & Lasso
  Explorer under `Labs/03_regression/`.
- Imported the supplied extracted v0.3 distribution. The ZIP was absent at the
  specified path. Windows `Zone.Identifier` metadata was excluded. The
  [original technical handoff](TAI_Lab_v0.3_Handoff.md) and
  [package integration note](V0.3_INTEGRATION_README.md) are preserved verbatim
  and retain the original layout and commands.
- Kept the shared CSS, chart helper and preview images in `assets/`, and
  preserved numerical kernels, templates, fixtures, tests and technical docs.
  Adapted relative links, generator root discovery, scripts, tests and workflows
  to `Labs/`. Rebuilt the three generated pages from source. The upstream lab
  README became [LAB_GUIDE.md](../LAB_GUIDE.md). The existing [Labs README](../README.md)
  retains its review process and now documents development commits and
  instructor-approved merges to `main`.
- The current housing generator blob
  `ee25416111bdfc23f323b681c4fa6758d27df5e9` differs from the original
  `5c169bcb3c6c255d89b52ef6d76a6760571279cd` in comments and a docstring.
  Executed both versions and confirmed exact data and dtype parity for the
  default calls to `load_housing` and `load_with_collinearity`. Updated the
  regularisation fixture's generator hash only. Numeric fixture values and
  original library version metadata are retained.

## Validation

From the repository root:

```bash
python3 Labs/scripts/build_all.py
python3 Labs/tests/run_all.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python Labs/tests/test_course_equivalence.py --require-notebooks
```

- Build freshness and four-page static offline/link audit passed. Node 22.22.0
  passed 298 invariant assertions, 96 polynomial RMSE comparisons,
  81 gradient comparisons and 1,000 regularisation geometry configurations.
- Strict course equivalence passed with NumPy 2.5.2 and scikit-learn 1.9.0.
  It checked exact gradient rows, the 4,000-step replay, polynomial seed-42
  samples and rounded checkpoints, independent Ridge and Lasso path checks,
  exact Lasso retained sets, collinearity and all three committed notebook
  output audits.
- The browser smoke script stopped at its prerequisite check because Playwright
  is absent from the local Python environment. The original injected Chromium
  results are historical. The integration run used the local Python environment.
  Fixture regeneration and revalidation under the pinned course container,
  real-browser offline navigation and manual accessibility checks remain open.

## Scientific review and next steps

The current course sources under `Lessons/03_regression/` govern acceptance.
See [Course Consistency First](COURSE_ALIGNMENT.md) for the experiment-to-source
matrix. Retain the course objectives and conversions for Ridge and Lasso,
including the unpenalised intercept. One notation item for instructor review
is the polynomial preset labelled `n = 120`. This matches the notebook's local
dataset-size variable, while root guidance uses \(n\) for feature count
and \(m\) for example count. The imported label is retained for review.

Claude Code should follow the [review log](../03_regression/review.md) and
record findings against the committed baseline. Full shared registry and
experiment components remain v0.4 work. Instructor approval is pending before
merge or release. No other lessons are in scope.
