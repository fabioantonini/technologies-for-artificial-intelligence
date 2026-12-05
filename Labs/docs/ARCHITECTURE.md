# Architecture — v0.3 scientific alignment

## Goals and operating constraints

Single repository, ten lessons, entirely static delivery. Both `file://` and GitHub Pages must use the **same artifacts**. Students need a browser and nothing else. Authors may use Python/NumPy/scikit-learn and Node.js for reference generation, reproducibility and testing, but **not as runtime dependencies**.

## Current layers

| Layer | Responsibility | Implementation |
|---|---|---|
| Catalogue | Landing page, per-lesson availability, navigation | `index.html`; links only for active experiments |
| Shared visual shell | Branding, site navigation, design tokens, responsive header, consistent learning prompt | `assets/theme.css`; common markup in each `page.template` |
| Lesson experiment | Controls, canvas charts, state transitions and educational prompts | `03_regression/{name}/page.template`, `ui.js` where applicable |
| Numerical kernel | Deterministic calculations, model fitting and objective | `model.js` in each experiment |
| Reference fixtures | Baseline data and independent Python/scikit-learn outputs | `reference.json`; `build_reference.py` |
| Distribution | One independent HTML page per experiment; browser-safe relative assets | `scripts/build_all.py` generates `index.html` |
| Quality gates | Independent numeric reference, invariants, local resource checks, interaction smoke tests | `tests/`, per-experiment `test.js` |

### Why standalone pages instead of a single-page application?

A single-file output per experiment avoids bundlers and browser restrictions on `file://` module and JSON loading. It also guarantees that an educator can distribute **one experiment** independently if shared chrome is omitted or packaged with it. The shared `assets/theme.css` and preview images are **local file dependencies**, not network dependencies; preserve relative paths when distributing the full lab. For a truly single-file individual simulator, the local shared CSS can be inlined by a future export script.

### Consolidation boundaries

The v0.2 baseline preserved the original kernels. v0.3 keeps the QR and gradient mathematical kernels, extends the polynomial seed-42 samples and corrects Ridge geometry to H+2λI. Housing fixtures are generated directly from the course source in euros. The added common architecture currently standardises **page structure, colour, navigation, build contract and release gates**. Each PoC still has its own canvas helpers and some duplicated internal CSS. v0.3 introduces a common `assets/chart.js` helper for logical canvas sizing, DPR and redraw. A full shared axes/legend/experiment framework and registry are deferred to v0.4.

### Runtime data flow

`user controls → local UI state → pure numerical model / embedded fixture → chart + metrics + explanation`.

Examples: polynomial `fit()` recomputes a model in browser; gradient `model().step()` updates parameters; regularisation geometry runs live while paths and housing fits are **precomputed**. Do not label precomputed paths as live retraining.

### Build and dependency boundary

```text
page.template + model.js + reference.json [+ ui.js/style.css]
          │ (Python stdlib, at development time)
          ▼
      index.html + assets/theme.css
          │ (any modern browser, offline)
          ▼
      controls / plots / metrics
```

No network calls, cookies, browser storage, user accounts or telemetry are needed. External documentation links are optional and should visibly be labelled as online.

## Proposal for a new experiment

Use `labs/lNN/short-kebab-name/{page.template,model.js,reference.json,test.js,index.html,README.md}`. Add `ui.js` or `style.css` only if useful. If the experiment is simple enough that a reference fixture is not necessary, document an independent mathematical validation instead. Update `scripts/build_all.py`, the homepage, smoke tests, validation notes and lesson source mapping in the same commit/PR.

The educational interface should always include **question, prediction, controls, visual change, numerical readout, explanation and return-to-course link**. Never invent dataset details; consult the corresponding notebook and handout first.
