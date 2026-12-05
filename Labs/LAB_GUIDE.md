# TAI Interactive Learning Lab

**Version:** 0.3.0 — L03 scientific alignment candidate
**Course:** Technologies for Artificial Intelligence, Università degli Studi dell'Aquila
**Repository:** <https://github.com/fabioantonini/technologies-for-artificial-intelligence>

The TAI Interactive Learning Lab is a small, entirely client-side learning environment that supplements the course's **slides, handouts, and notebooks**. Each experiment invites students to **predict → change → explain**. The first release contains three Lesson 03 (Regression) explorers and a landing page for the full ten-lesson course.

## Run (no installation)

In the local course checkout, **open `Labs/index.html`** in a browser. All CSS, JavaScript, and datasets required to run are local. External links to source notebooks and the course repository are informational and optional. A network connection is not required for any simulation. No accounts, package managers, or server are required **at runtime**.

Direct `file://` loading is the intended delivery mode. In the authoring sandbox, browser policy blocked navigations to both local files and localhost; consequently this release has **not yet passed a direct file double-click acceptance test**. Browser rendering and interactions passed via locally injected HTML/CSS (see `tests/browser_smoke.py`). This limitation is documented, not hidden.

## Available experiments

| Experiment | Question | Grounding |
|---|---|---|
| [Polynomial Regression Explorer](03_regression/polynomial/index.html) | Why do training and test errors differ as the degree increases? | L03 Notebook 02 |
| [Gradient Descent Explorer](03_regression/gradient/index.html) | How do scaling and step size affect optimisation? | L03 Notebook 01 |
| [Ridge & Lasso Explorer](03_regression/regularisation/index.html) | Why does regularisation help, and how do Ridge and Lasso differ? | L03 Notebook 03 |

**Status:** only Lesson 03 is implemented. Homepage entries for Lessons 01, 02, and 04–10 are planned, not simulations.

## Working on the lab

```bash
# From the repository root, development tools only:
python Labs/scripts/build_all.py          # regenerate the three self-contained HTML pages
python Labs/scripts/build_all.py --check  # detect stale builds
python Labs/tests/run_all.py              # stdlib Python + Node.js

# Optional browser smoke tests (not needed by students)
python Labs/tests/browser_smoke.py         # file:// by default; optional Playwright
# In the sandbox only: append --mode injected
# In course checkout / pinned environment:
python Labs/tests/test_course_equivalence.py --require-notebooks
```

Individual PoC reference builders use NumPy and scikit-learn as **development-only** dependencies. They are intentionally **not** run in the default build: shipping new references requires revalidation and comparison against course datasets/notebooks. Never install Python or Node.js just to run the HTML lab.

## Structure

```text
Labs/
  index.html                # lesson catalogue / homepage
  assets/theme.css          # shared palette, site navigation, responsiveness
  assets/chart.js           # shared logical canvas sizing and resize helper
  assets/previews/          # local preview images, no image CDN
  03_regression/
    polynomial/             # model.js, reference.json, page.template, test.js, index.html
    gradient/               # same source/build pattern
    regularisation/         # adds ui.js and style.css
  scripts/build_all.py      # deterministic zero-dependency HTML build
  tests/                   # numerical, offline-link, and browser-smoke tests
  docs/                    # architecture, visual/teaching standard, verification, workflow
  AGENTS.md                # scoped instructions for AI contributors
```

**Authoritative sources:** `model.js`, `page.template`, `reference.json` and, where present, `ui.js` / `style.css`. Each `index.html` is a generated, distributable artifact. Edit the sources, rebuild, and run tests; do not make manual changes only to generated HTML.

## Testing & release discipline

See the [current handoff](docs/HANDOFF.md) for integration results and open review gates. The [v0.3 numerical validation report](docs/NUMERICAL_VALIDATION.md) records the package author's earlier tests, including injected Chromium checks. The fixtures record their actual library versions.

The [Course Consistency First](docs/COURSE_ALIGNMENT.md) requirement is binding: match the reviewed course terminology, symbols, normalisation, units and expected values. [Pedagogical standard](docs/PEDAGOGICAL_STANDARD.md), [Decision log](docs/DECISION_LOG.md) and [Task handoff](docs/TASK_HANDOFF.md) are the cross-agent reference documents.

## Licence and course compatibility

This lab is intended to be integrated into the existing course repository. Preserve its existing split between MIT-licensed code (`LICENSE-CODE`) and CC BY-NC-SA 4.0 teaching materials (`LICENSE`) and explicitly classify new files when integrating. The original course requires English-only learning materials and no runtime network dependency. The lab follows both rules. It is not a replacement for the course's evidence and experimental methodology.
