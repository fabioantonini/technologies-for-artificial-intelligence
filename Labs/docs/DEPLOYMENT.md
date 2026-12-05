# GitHub integration and Pages deployment plan

Target repository: `fabioantonini/technologies-for-artificial-intelligence` (`main`). The repo's root already has `CLAUDE.md`, `LICENSE`, `LICENSE-CODE`, `README.md`, `Lessons/` and `tools/`. This package is designed as an **additive** change.

## File layout in the repository

The lab and its workflows are integrated on `interactive-lab`. The Pages
workflow uploads `Labs/` as the website root. The planned address is
`https://fabioantonini.github.io/technologies-for-artificial-intelligence/`.

## Validation and release

Run `python Labs/tests/run_all.py` from the repository root and follow the
[review handoff](HANDOFF.md). Validation runs on relevant pull requests and
main-branch pushes, and can be dispatched manually. It checks generated files,
Node tests and course equivalence in the pinned development environment.

Deployment requires instructor approval, GitHub Pages configured to build
from GitHub Actions, a manual dispatch from `main`, and successful reusable
validation. Course notebook links point to optional online references, with
handout section numbers shown in the lab. Dual local and Pages link generation
is deferred to v0.4.

## Optional root README addition (proposed, not applied)

```md
## Interactive Learning Lab

Explore the [TAI Interactive Learning Lab](Labs/index.html):
three offline, browser-based experiments for Lesson 03 (Regression),
with activities for other lessons planned. No installation or network needed
when the repository is available locally.
```

## Publication acceptance checklist

- PR diff only adds intended files; no course-data drift or dependency changes.
- Source references reviewed against a pinned course commit; all test commands pass.
- Local HTML opens and navigates in Chrome/Edge/Firefox with the network disabled.
- No console errors, external requests or layout overflow on desktop/mobile.
- GitHub Actions job is green; generated page has working same-origin local links from the project subpath.
- Licence scope and attribution accepted by instructor; root guidance updated if needed.
- Published site URL and version recorded in release note after successful deployment.
