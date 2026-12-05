# TAI Interactive Learning Lab v0.3 — independent review request

**Task:** LAB-004 — Review scientific alignment and validate in the official course environment.
**Implementer:** ChatGPT. **Independent reviewer:** Claude Code.
**Source of truth:** `fabioantonini/technologies-for-artificial-intelligence`, approved course head `016c29915ef4572b50555f2d10970572012336b7`. Do not modify the existing course or publish the lab.

## Instructor requirement (mandatory)

**Course Consistency First.** A student moving from handout to slides to notebook to lab must encounter the same terminology, mathematical symbols and subscripts, definitions, objective functions, normalisations, units, feature names, and meanings of parameters. Review actual course material, not only summaries. Do not silently introduce a competing convention or resolve conflicting sources. Every experiment must be traceable to a course section or cell and reproduce its relevant notebook preset. English-only content; offline HTML/CSS/JavaScript with no external runtime dependencies.

## Review inputs

Extract `TAI_Interactive_Lab_v0.3.zip` in a scratch directory. Read `InteractiveLab/AGENTS.md`, `docs/COURSE_ALIGNMENT.md`, `docs/PEDAGOGICAL_STANDARD.md`, `docs/DECISION_LOG.md`, `docs/TASK_HANDOFF.md`, `docs/NUMERICAL_VALIDATION.md`, and `docs/RELEASE_CHECKLIST.md` inside the ZIP. Consult the current course `CLAUDE.md`, L03 handout, slides and notes, all three notebooks, commentary, quiz, exercise, and the previous independent review and C-5 handoff. Inspect the sources and generated pages rather than trusting this report.

## Implemented changes

- Polynomial: `alpha` in scikit-learn units, derived course λ, correct headline, explicit notebook presets, exact seed-42 samples at every selectable n, n=120 experiment, guided prediction and feedback, accessible error-by-degree table.
- Gradient: course curvature/condition symbols and status messages, exact 4,000 steps, work-limit distinguished from numeric stop.
- Regularisation: full squared Ridge penalty in the toy geometry; corrected first-order tests; separate grids in actual estimator alpha; fit and display in EUR; exact Lasso retained feature sets; Ridge alpha=10; raw and standardised table units and seed-42 combined contribution. Both housing reference builders import the real course generator.
- Shared: responsive logical pixel/DPR canvas helper, darkened gold series, canvas roles, toggle buttons, one build entrypoint, expanded browser smoke, PR validation and manual deployment separated. Registry and full shared chart/experiment components remain v0.4.

## Reproduction and acceptance

The implementation environment was Python 3.13, NumPy 2.3.5, sklearn 1.8.0, Node 22.16. All shipped static and Node checks passed; 96 polynomial RMSE comparisons, 81 gradient comparisons, 1000 geometry KKT cases, 298 complementary assertions (not distinct properties). The exact generator blob `5c169bcb3c6c255d89b52ef6d76a6760571279cd` was retrieved and used. Independent housing path checks passed against closed form and KKT; 450/150 gradient rows matched exactly, as did rounded notebook checkpoints, Lasso feature sets and collinearity examples. The strict local notebook text audit was explicitly skipped because only the generator was mounted, though relevant notebook code/outputs were inspected remotely. Eight Chromium tests passed via HTML injection at widths 390/1280, DPR 2, offline context; file navigation was blocked by sandbox policy.

Please perform the following:

1. Review the diff against the v0.2 baseline and the approved C-5 report, paying particular attention to N-1, L-1–L-5, A-1, M-1, R-2/R-3, T-1 and O-2. Check for any new defects.
2. In a scratch copy of the lab with access to the actual course checkout, regenerate all three `build_reference.py` fixtures inside `tai_course` (NumPy 1.26.4 / sklearn 1.3.1). Record and investigate differences, particularly the ill-conditioned unpenalised polynomial fit. Set `TAI_COURSE_ROOT` to the actual course root if the lab is not in it. Do not overwrite or stage unrelated files. Rebuild and run:
   ```bash
   python InteractiveLab/scripts/build_all.py
   python InteractiveLab/tests/run_all.py
   python InteractiveLab/tests/test_course_equivalence.py --require-notebooks
   ```
3. If an ordinary browser is available, run `python InteractiveLab/tests/browser_smoke.py` with Playwright, test local navigation and offline behavior, and visually inspect desktop/mobile charts. If unavailable, state the limitation. `--mode injected` is a rendering test only.
4. Check the actual course symbols, language, formulas, exact numeric presets, units and student-facing explanations; report any divergence. Verify both workflow files, including PR gate and absence of automatic deployment. Do not deploy or merge.
5. Produce a Markdown report of confirmed defects, suggestions, remaining gates, source references, commands and results. Distinguish tests run in the official environment from earlier claims. Record any regenerated fixtures separately for instructor review. Do not start L04 yet.

## Remaining gates

Independent review, pinned container regeneration, strict notebook audit, ordinary-browser file navigation with network disabled, manual accessibility, full common registry and components in v0.4, instructor-approved PR and Pages release. The v0.3 ZIP is an implementation candidate, not an accepted production release.
