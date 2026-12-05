# Pedagogical standard

The lab complements, rather than replaces, the handout, slides and notebook. Its distinctive role is active experimentation. **Course Consistency First** is a hard acceptance criterion; see `COURSE_ALIGNMENT.md`. All student-facing material is in English and uses the course's exact terminology, symbols, subscripts, equations, normalisations, units, and names of features and parameters.

## Design an experiment

1. Study the current lesson sources and extract the course's terminology and expected learning outcomes. Trace each fact and reference number to a section, cell or reproducible calculation.
2. Ask the student to predict a result, preferably before observing the answer. Name a predictable mistake that is reasonable but incorrect.
3. Provide a control or explicit notebook preset to test the prediction. Restore the complete preset, including dataset, seed, split, noise, preprocessing and parameters. Distinguish genuine live calculations from precomputed fits. Do not present interpolation as an exact training result.
4. Display numerical and visual feedback in the same units as the course; support reading charts through accessible labels and tables where possible. Explain the mechanism, using the course's intuitions (e.g. coefficients working in opposition; disc versus diamond; the intercept still crawling).
5. Link or identify the relevant handout section and notebook. Expand acronyms at first use. Never teach model selection from exposed test scores as a valid evaluation procedure.
6. Validate against an independent numerical oracle and the source notebook's committed output, then obtain independent scientific and pedagogical review.

## Definition of done

- Alignment matrix with source commit, relevant sections and notation checked; conflicts raised before implementation.
- Course notebook presets reproduce expected numerical checkpoints, including the lesson's characteristic number where applicable.
- Model kernels have documented assumptions and numerical tests; tests include scaling, splits and edge cases as appropriate.
- Offline execution and navigation verified from local files, with no external runtime dependencies.
- Responsive charts, contrast, keyboard focus, accessible controls and textual equivalents reviewed.
- Predict–Change–Explain is a real activity, not merely a banner; the student can test and explain a prediction.
- Current generated files, handoff and validation record committed; PR reviewed by a different agent and approved by the instructor.

The polynomial explorer includes the first complete guided experiment in v0.3. Extending this mechanism across the gradient and regularisation pages and extracting a common experiment component remain v0.4 work.
