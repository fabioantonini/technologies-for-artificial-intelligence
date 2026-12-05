# ChatGPT ↔ Claude collaboration protocol

This document is the shared **contract**, not a model-specific prompt. Keep it in the repository so the two agents receive the same requirements and so disagreements are visible in PR review.

## Role separation

- **Codex (implementer):** consult the course files, implement and test the change on `interactive-lab`, and record source references and results.
- **Claude Code (independent reviewer):** start from the committed diff and source material. Check learning objectives, numerical correctness, preprocessing and potential data leakage, accessibility, offline operation, and whether the tests exercise the claims. Append dated findings to the lesson review log.
- **ChatGPT:** advise on architecture, science and pedagogy, and coordinate project decisions with the instructor.
- **Instructor:** resolves discrepancies and chooses what to merge/release. Neither agent is an authority for acceptance solely by claiming its tests pass.

Coordinate through Git commits and Markdown handoffs. Codex and Claude Code take turns editing the shared checkout.

## Single source of truth

- **Course:** original lesson notebook, handout, slides and speaker notes, tracked by source path + SHA.
- **Simulator:** source files, fixtures and tests under `Labs/`; not the generated `index.html` alone.
- **Project decisions:** `docs/ARCHITECTURE.md`, `docs/DESIGN_STANDARD.md` and `docs/DECISION_LOG.md`. **Course consistency gate:** `docs/COURSE_ALIGNMENT.md` and `docs/PEDAGOGICAL_STANDARD.md`.
- **Work queue and evidence:** `docs/HANDOFF.md`, `docs/ROADMAP.md`, and `docs/NUMERICAL_VALIDATION.md`.
- **Policies:** repository root `CLAUDE.md` plus `Labs/AGENTS.md`. Do not copy and fork root policies.

## Minimum handoff entry

```markdown
### Task: <ID and short name>
- Status: proposed | implementing | review | accepted | blocked
- Owner / reviewer: ...
- Goal and explicit non-goals: ...
- Course source paths and commit SHA: ...
- Mathematical objective, assumptions, units: ...
- UI learning cycle (predict → change → explain): ...
- Changed files / generated artifacts: ...
- Reference computation and reproducibility: ...
- Commands run and exact results: ...
- Reviewer findings and disposition: ...
- Known limitations / follow-up: ...
```

## Workflow

1. Confirm ownership of the shared `interactive-lab` checkout. Record the scope and source SHA in the handoff.
2. Implement the **numeric kernel first**; validate against independent Python/NumPy/scikit-learn results or analytical identities. Include reproducibility seeds, units and conventions.
3. Implement controls, visual feedback, explanation and keyboard support. No network runtime and no new npm dependency.
4. Rebuild generated HTML, run `tests/run_all.py`; run optional browser smoke and the manual `file://` checklist.
5. Ask the independent reviewer to inspect the diff. Record each finding as accepted, rejected with reason, or deferred; update tests when findings expose missing cases.
6. Open a PR; instructor approves integration. Do not auto-merge.

## Context prompt to share with either agent

> Work on the TAI Interactive Learning Lab within `Labs/` of the Technologies for Artificial Intelligence repository. Read the root `CLAUDE.md`, then `Labs/AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/DESIGN_STANDARD.md`, `docs/TASK_HANDOFF.md` and the target lesson's original notebook/handout before editing. The student-facing interface is English, framework-free and runs offline from `file://`. Maintain exact course terminology, symbols, subscripts, equations, normalisation, units, and mathematical equivalence. Read `docs/COURSE_ALIGNMENT.md` and `docs/PEDAGOGICAL_STANDARD.md`. Never tune on exposed test values. Make a scoped change, regenerate HTML, run tests, and hand off a reproducible diff and explicit limitations. Do not publish/merge without instructor review.
