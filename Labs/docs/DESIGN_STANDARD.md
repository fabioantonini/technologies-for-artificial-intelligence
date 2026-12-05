# Design and instructional standard — v0.3

## Look and feel

A calm scientific-laboratory identity derived from the existing PoCs. All fonts are system-provided. There are no external fonts or images.

| Role | Token / value | Usage |
|---|---|---|
| Deep teal | `#193c48` | Site navigation |
| Lab teal | `#236d7a` | Primary interaction, headings and focus area |
| Dark text | `#1c3441` | Body text |
| Muted text | `#526977` | Supporting labels |
| Panel white | `#ffffff` | Cards and controls |
| Background | `#f4f7f7` | Page background |
| Line | `#d7e3e5` | Borders and separators |
| Amber | `#f2bf69` | Homepage call to action; not a severity badge |

**Scientific series colours inherited from the PoCs:** teal `#2e7d8a` (often train / regularised), terracotta `#9c4221` (often test), blue `#3978bd` (fit / alternative series); keep a local legend because semantics vary by chart. Do not encode important distinctions by colour alone.

Layout: simple max-width content (up to 1,360 px on individual experiments), controls on the left at desktop, stacked on narrow screens. Prefer CSS Grid, no fixed pixel widths that force horizontal scrolling. Body text about 15 px, labels at least 12 px. Use native input, output, button, select elements.

## Common page anatomy

1. Persistent lab navigation (catalogue + adjacent L03 experiments).
2. Lesson eyebrow, concise question-driven `h1`, one-line topic/context.
3. Standard *Predict → Change → Explain* learning guide.
4. Experiment controls plus an immediately visible representation and at least one numeric metric.
5. Three student questions: one predictive, one exploratory, one interpretive.
6. Caution or limitations (when exposed test sets, different scaling conventions, approximation, or illustrative data are present).
7. Pointer to exact course notebook, preferably the relevant cell/section.

Every simulator starts from a defensible, memorable preset and includes a reset action. Numeric units and preprocessing conventions must be adjacent to their values. If an algorithm is precomputed, say so plainly.

## Accessibility baseline

- Set `lang="en"`, one `h1`, visible headings and button names.
- Label each control; show numeric value and units while it changes.
- Give keyboard users a visible focus ring and avoid hover-only actions.
- Provide canvas labels, legends and textual metrics. Longer-term target: accessible tabular equivalents for all charts, live updates for key outcomes, keyboard-tested canvas alternatives.
- Honour `prefers-reduced-motion` for transitions. Avoid rapid flashing; use pause/reset on animated experiments.
- Verify 390 px and 1280 px widths; test manually with browser zoom, screen reader and keyboard before general release.

## Valid teaching claims

A GUI must help students discover rather than merely watch an animation. Keep the question visible, avoid overstating causation or validation, and distinguish **training**, **validation** and **held-out test**. With the visible test score in a simulator, choices are exploratory only. Numerical outputs are reproducible and never manually hardcoded in student-facing text without reference checks.

## Course Consistency First
The course terminology, symbols, equations, units, source references and numerical checkpoints are normative. See `COURSE_ALIGNMENT.md` and `PEDAGOGICAL_STANDARD.md`. The shared canvas sizing helper uses logical CSS pixels and devicePixelRatio; resize/redraw without changing model coordinates. A full common chart API and manual accessibility acceptance remain open.
