# Cross-agent handoff — 29 November 2026

## LAB-001 — L03 PoC consolidation (v0.2)
Completed locally, independently reviewed by Claude. No repository integration.

## LAB-002 — Course C-1 to C-5 correction
Claude corrected course materials. Instructor authorised publication. Remote main verified at `016c29915ef4572b50555f2d10970572012336b7`. Do not edit the course files as part of lab work.

## LAB-003 — Scientific alignment (v0.3)
**Implementer:** ChatGPT. **Status:** implemented candidate; awaiting independent review. Binding source: C-5 change report §6 and course `CLAUDE.md`, L03 handout and notebook source/output cells. See `COURSE_ALIGNMENT.md`, `DECISION_LOG.md`, `NUMERICAL_VALIDATION.md` and `RELEASE_CHECKLIST.md` for details.

- Polynomial: display scikit-learn alpha and derived λ, exact largest-coefficient headline, notebook data at every selectable n with seed 42, notebook presets including n=120, first guided experiment, RMSE table.
- Gradient: course curvature/condition symbols, exact 4,000 iterations, rigorous stability messages, separate work-cap and numerical failure states.
- Regularisation: mathematical Ridge penalty corrected to full squared norm and tested; separate grids in actual sklearn alpha; fit and display in euros; exact Lasso retained sets, Ridge alpha 10, raw unit table and seed-42 example. Source data imported from verified generator, no transcription.
- Shared: responsive logical/DPR canvas helper, darkened low-contrast gold, improved canvas roles and toggle-button semantics, common build entrypoint, portable expanded browser smoke, PR validation separated from manual deployment. Full registry and chart/experiment consolidation deferred.
- Course Consistency First is an explicit permanent instructor requirement.

## LAB-004 — Independent review and official-environment acceptance (next)
**Reviewer:** Claude Code. Do not modify the existing course or publish the lab. Read v0.3 and the current lesson sources. Regenerate references inside `tai_course`, compare fixture outputs (report any version-dependent differences), rebuild and run `tests/run_all.py` and `tests/test_course_equivalence.py --require-notebooks`. Check notebook terminology, exact presets, units, equations and symbols. Use real browser if available, otherwise state the limitation. Review changes against N-1, L-1–L-5, A-1, M-1, R-2/R-3 and T-1/O-2 of the original review. Check that the generated HTML has no runtime dependencies. Produce a Markdown report, separating confirmed defects, suggestions, remaining gates and code changes if any. Do not commit unrelated changes or deploy.

## LAB-005 — Common framework (v0.4)
Only after v0.3 review: registry, common chart and controls API, guided experiments on every page, complete chart labels/accessibility and course-link strategy; numerical kernels stay separately tested. Then v0.5 PR integration and publication by instructor approval.

## Repository integration

See [HANDOFF.md](HANDOFF.md) for the LAB-003 import, local validation evidence,
and the LAB-004 entry point. The original implementation handoff is preserved
in [TAI_Lab_v0.3_Handoff.md](TAI_Lab_v0.3_Handoff.md).
