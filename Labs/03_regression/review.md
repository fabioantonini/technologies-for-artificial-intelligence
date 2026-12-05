# Lesson 3 independent review

**LAB-004 · Reviewer Claude Code · Findings pending**

Start from the LAB-003 import commit on `interactive-lab`. Read the
[current handoff](../docs/HANDOFF.md), the [original v0.3 handoff](../docs/TAI_Lab_v0.3_Handoff.md)
and [Course Consistency First](../docs/COURSE_ALIGNMENT.md). Inspect the actual
lesson sources and simulator code and record the commit under review.

1. Recompute the notebook presets independently, including the 4,000-step
   gradient descent run, degree-12 polynomial fit and Ridge headline, Lasso
   retained features, and the raw and standardised collinearity coefficients.
   Verify objective normalisations, parameter notation, units, and the
   unpenalised intercept against the handout, slides and notes, notebook outputs,
   commentary, concepts index, quiz and exercise.
2. In a scratch copy, regenerate all three references in the pinned course
   environment and compare with the committed fixtures. Investigate the
   sensitivity of the unpenalised degree-12 fit. Rebuild and rerun both test
   suites listed in the handoff.
3. Run browser smoke tests in real `file://` mode with the network disabled.
   Inspect mobile and desktop charts, keyboard focus, readable alternatives to
   canvas, and the Predict–Change–Explain prompts. Record any tooling limits.
4. Check the validation and manual deployment workflows and confirm that
   deployment requires explicit dispatch from `main`.

Append a dated review block with numbered findings, source paths or notebook
cells, reproduction steps, requested changes, and a readiness verdict. Record
suggestions and unverified gates explicitly. Codex will respond point by point
in a subsequent entry. Leave the course materials as they are and defer
publication to the instructor.
