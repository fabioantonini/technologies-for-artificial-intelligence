# AI contributor instructions — TAI Interactive Learning Lab

Scope: `Labs/**`. Follow the repository's root `CLAUDE.md` for overarching course pedagogy, language, licensing and validation. If guidance conflicts, surface the conflict before changing production code; do not silently override an existing course rule.

## Non-negotiable properties

1. All student-facing text, source comments, commit messages and documentation in **English**.
2. Everything needed at runtime is committed and accessible offline through local relative paths: **no CDN, npm runtime bundle, network calls, fonts, hosted model, API keys, service worker, remote analytics, or framework**.
3. Keep model implementations separate from presentation. Prefer vanilla HTML/CSS/JavaScript. Embed reference data into generated HTML for reliable `file://` use (no `fetch()` or ES module import at runtime).
4. Mathematical results must match an independent reference, or be justified by clearly documented analytical invariants. Test finite values, boundary conditions, scaling, seeding, and leakage. Never claim tests that were not run.
5. Never encourage hyperparameter selection on a displayed test score. The L03 test data are shown to teach generalisation, not to choose final hyperparameters. Explicitly label illustrative/synthetic examples, and distinguish them from actual course datasets.
6. Do not copy material from restricted commercial learning products. Source every dataset, generated value and algorithmic choice to an existing course file or an independent derivation.
7. Honour keyboard focus, readable contrast, mobile layouts and reduced motion. Charts need visible labels and where practicable a textual equivalent. Report unfinished accessibility work.
8. Treat `03_regression/*/index.html` as generated; always change `page.template`, `model.js`, `ui.js`, or `style.css` first and run `scripts/build_all.py`.
9. Keep changes scoped to `Labs/` and its deployment workflow. Do not alter lessons or root `CLAUDE.md` without a separate reviewed proposal.
10. Do not publish, merge or modify the main repository as an accidental side effect of prototyping; use a feature branch and a pull request after instructor approval.

11. **Course Consistency First:** consult the current reviewed course sources before coding. Match the precise terminology, mathematical symbols/subscripts, definitions, normalisations, feature names, units and notebook results. Record the alignment matrix and pinned source commit in `docs/COURSE_ALIGNMENT.md` (or its per-lesson extension). If sources disagree, ask the instructor rather than adopting an invented convention. See `docs/PEDAGOGICAL_STANDARD.md`.

## Required handoff for each change

Codex implements, tests and documents the lab. Claude Code performs the independent scientific, pedagogical and software review. ChatGPT advises on architecture and pedagogy. The instructor decides scientific discrepancies and approves releases.

Work on `interactive-lab` and coordinate through focused Git commits and Markdown handoffs. Check the branch, working tree and active ownership before editing. If Claude Code is editing, wait for its handoff. Reviewers append dated findings to the lesson's `review.md`, and authors respond point by point. Candidates and reviews may be committed on the development branch. Instructor approval is required before merging into `main` or publishing.

Document the lesson and concept, student prediction/change/explanation loop, course source paths, formula and parameter definitions, reproducibility protocol, tests run and results, known limitations, and changed files. Update `docs/HANDOFF.md` for the current task and record numerical evidence in `docs/NUMERICAL_VALIDATION.md`. See `docs/AI_COLLABORATION.md`.

**Suggested first command:** `python Labs/tests/run_all.py`
