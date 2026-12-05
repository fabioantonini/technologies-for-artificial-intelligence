# Decisions

| ID | Date | Decision and rationale |
|---|---|---|
| D-001 | 2026-11-27 | Keep HTML/CSS/JS static and dependency-free at runtime; one generated page per experiment. |
| D-002 | 2026-11-27 | Instructor-approved C-5 course convention (remote main `016c299`): α is learning rate; λ is mathematical strength; `alpha` is a scikit-learn parameter. Preserve numeric experiments and report actual estimator arguments. |
| D-003 | 2026-11-29 | Instructor requires Course Consistency First: terminology, symbols, equations, units and checkpoints are acceptance requirements. The repo at a pinned commit is authoritative. |
| D-004 | 2026-11-29 | v0.3 implementation decision: separate Ridge/Lasso alpha grids in the housing tabs; fit and display in euros; exact notebook presets; toy geometry uses full Ridge squared penalty. This avoids misleading shared scales and unnecessary unit differences. |
| D-005 | 2026-11-29 | v0.3 implementation decision: keep the original QR and gradient kernels (except adding notebook-size fixture support), change only the Ridge geometry factor required by C-5, and use direct source generator imports. Add shared responsive canvas sizing without a full chart-engine refactor. |
| D-006 | 2026-11-29 | Split PR validation from manual Pages deployment. Do not publish without instructor approval. The workflows are proposed code, not executed on GitHub in this environment. |
| D-007 | 2026-11-29 | v0.3 is a scientific alignment candidate, not an accepted reference release. Pinned-container regeneration, ordinary-browser file navigation, independent review, broader accessibility and remaining v0.4 work are explicit open gates. |
