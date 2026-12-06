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

---

## Round 1 · Claude Code · 5 December 2026

**Under review:** `interactive-lab` at `c851b814acbd995e610a2c6698abd541ac69258a`
(local commit, not pushed). Course sources: the same tree, whose `Lessons/` equal
`main` at `462b2c4`.

**Verdict: not ready.** The numbers are right. Every value the three pages show on a
notebook preset matches the committed notebook outputs and the handout, and I
recomputed each one by a route that does not use the lab's code. What blocks
acceptance is Course Consistency First: four places where the lab writes a symbol or
a word the lesson does not use (points 1-4), and one preset labelled as the
notebook's when it is not (point 5). Then the fixtures must be regenerated in the
pinned environment (point 6). Points 7-16 are smaller and can go in the same round.

### What I ran

| Check | Environment | Result |
|---|---|---|
| `build_all.py --check`, `tests/run_all.py` | host, Node 22.22.0 | PASS: 3 pages current; 4 pages offline-clean; 298 assertions; 96 polynomial comparisons (max rel. 2.0e-7); 81 gradient (3.5e-13); 1,000 geometry cases (KKT 1.0e-14) |
| `test_course_equivalence.py --require-notebooks` | `tai_course`: NumPy 1.26.4, scikit-learn 1.3.1, Python 3.11.10 | PASS, no skips; all three committed-output audits pass |
| Regenerate the three `build_reference.py` | `tai_course`, scratch copy, `TAI_COURSE_ROOT` set | gradient: identical; polynomial: 62 values differ, max rel. 3.1e-9 (degree-12 OLS test RMSE 24,655.72643 → 24,655.72635); regularisation: 2,113 values differ, max rel. 5.4e-9. Rebuild + `run_all.py` with the pinned fixtures: PASS |
| Independent replay of Notebook 02 | `tai_course`, my own script: one `default_rng(42)`, `uniform` then `normal(0, 22)`, as in cell 4 | degree 1/2/3: 113.3/212.1, 17.6/17.4, 17.5/16.9; degree 12 OLS: 13.6/24,655.7, largest 3,097,038,010; `Ridge(alpha=0.01)` 18.0/22.8, 364.7; `alpha=1` 44.5/105.2, 156.5; `alpha=100` 96.0/227.6, 6.3; n = 120: degree 2 test 21.3, degree 12 test 22.1. Lab JS gives the same to 4 significant figures (unpenalised largest 3.0970384e9 vs 3.0970380e9, shown as "≈ 3.1 billion") |
| Gradient kernel vs Notebook 01 cell 19 | Node, lab `model.js` | 4,000 steps at 8e-5: w = 2,368.6125, b = −1,350.9083, J = 768,409,572; exact 2,785.24 / −51,025.22: match |
| Regularisation fixture vs Notebook 03 cells 11, 14, 16, 17 | Node | Lasso kept sets 6/5/3/1 at 1,000/10,000/20,000/40,000: match; OLS splits 9,261/−640 … 39,061/−3,402: match; `Ridge(alpha=10)` splits 39,279/39,270 … 40,697/40,634: match; seed-42 combined 2,424 €/m²: match |
| Real `file://`, network blocked | Windows Chrome headless, a copy under `%TEMP%`, proxy to a dead port and all host names unresolvable | All four pages load and compute; values read from the rendered DOM (e.g. degree table 590.08 at 9, 24,655.73 at 12; κ = 152,920.31; `Ridge(alpha=10)` λ = 0.01111, m = 450) |
| Visual, 1280 px | screenshots of the four pages | readable; one layout fault (point 15) |

**Not done, and why.** Playwright is not installed on the host or in the container,
so `browser_smoke.py` was not run and nothing clicked through the navigation links.
The 390 px screenshots are inconclusive: Chrome on Windows will not make a window
that narrow, so the page was laid out wider than the capture. Keyboard,
screen-reader and 200% zoom checks have not been done. These three stay open gates.

### Required before the next round

1. **`polynomial/page.template`: "Dataset size" and the preset "More data (n = 120)".**
   In the course, n is the number of features and m the number of examples
   (`CLAUDE.md`, shared notation). The notebook's `n` is a code variable, and the
   course writes it in code type ("raise `n` from 30 to 120", Notebook 02 "Try this").
   It also counts train and test together: at 120 observations m = 84.
   *Change:*
   - slider label: "Number of observations (train + test)";
   - preset label: "More data: 120 observations";
   - status line: "120 observations (the notebook's `n = 120`): 84 training (m), 36 test".

   Use `n` only in code type, and only when quoting the notebook.
2. **Geometry tab: ρ for the correlation.** Lesson 3 writes the correlation of two
   standardised features as r, with this very matrix: commentary, worked example
   "two standardised features, rising correlation" (`regression_commentary.md`
   around line 601); atoms cells 33-35, "the matrix with 1 on the diagonal and r off
   it".
   *Change:* `regularisation/page.template` label "Feature correlation ρ", the
   formula `H = [[1, ρ], [ρ, 1]]` and question 3 all use r.
3. **‖w‖₂² for the Ridge penalty.** The course writes ‖w‖² and ‖w‖₁, never ‖w‖₂:
   `regression.md` §6.1 table and equations, and the `CLAUDE.md` λ row.
   *Change:*
   - `polynomial/page.template` footnote ("SSE + `alpha`‖w‖₂²" and "J + λ‖w‖₂²");
   - `regularisation/page.template` formula panel ("Ridge: P = ‖w‖₂²");
   - "λ multiplies the full squared L2 norm": the course's words are "Ridge charges
     the sum of squared coefficients";
   - `docs/COURSE_ALIGNMENT.md` approved-conventions list.
4. **`polynomial/page.template`: "Noise σ (kWh)" and "y = 240 + 1.15(t − 18)² + ε".**
   Lesson 3 uses neither σ nor ε here. Notebook 02 cell 4 prints
   "true relationship: consumption = 240 + 1.15 (temp − 18)²", and the handout
   (§6.4) says the noise "standard deviation is 22 kWh".
   *Change:* "Noise standard deviation (kWh)", and the callout
   "True relationship: consumption = 240 + 1.15 (temp − 18)², plus Gaussian noise
   (standard deviation 22 kWh in the notebook)".
5. **`regularisation/ui.js`, tab 02: the Ridge "Notebook preset" is not the
   notebook's.**
   - `pathPresets()` and `pReset` select `Ridge(alpha=10)` on the six-feature
     housing data. Notebook 03 never fits that model: its `Ridge(alpha=10)` is on
     the collinear data (cells 14, 17, tab 03 here). The cell 9 path is a sweep
     (`np.logspace(-2, 5, 60)`) with no single preset.
   - The buttons `Ridge(alpha=0.01)`, `Ridge(alpha=1)` and `Ridge(alpha=100)` carry
     exactly the labels of the degree-12 table in handout §6.4, which is a different
     dataset.

   *Change:* for Ridge, call the default "Example point on the path" (or start at
   OLS). Caption the Ridge buttons "points on the housing path (the §6.4 table is
   the degree-12 temperature fit, in the Polynomial explorer)". Leave the Lasso
   presets as they are: they are Notebook 03 cell 11.
6. **Fixtures from the pinned environment.** All three `reference.json` were made
   with NumPy 2.3.5 / scikit-learn 1.8.0. Under the course's pins they reproduce to
   5.4e-9 relative, and every gate passes, so nothing visible changes.
   *Change:* regenerate inside `tai_course`, rebuild, rerun, commit:

   ```bash
   docker exec -w /home/jovyan/work tai_course bash -c 'for d in polynomial gradient regularisation; do (cd Labs/03_regression/$d && TAI_COURSE_ROOT=/home/jovyan/work python build_reference.py); done'
   ```

   Then fix ownership (`chown 1000:100`), as for notebooks. Also add the
   `provenance` block (generator blob, NumPy, scikit-learn) that the regularisation
   fixture has to the polynomial and gradient fixtures.

### Smaller points, same round

7. `polynomial/page.template`, `draw()`: at OLS the page prints "Mathematical
   λ = alpha/(2m) = 0.000 (m = 21)". Print "λ = 0: ordinary least squares, no
   penalty".
8. `regularisation/ui.js`, `col()`: the correlation is shown to 7 decimals
   (0.9999994). Notebook 03 cell 14 prints 0.999999. Use 6 decimals.
9. `regularisation/ui.js`, `derived()`, Lasso: "equivalent Lasso alpha = 1 k€" puts
   a unit on an argument. Use handout §6.1's sentence: "for Lasso, λ carries the
   units of the target, so a price in thousands of euros needs an `alpha` a
   thousand times smaller (here `Lasso(alpha=1)`)".
10. `polynomial/page.template`, `checkRidge` feedback: "returns near the noise
    floor". Use the handout §6.4 wording and numbers: "the test error falls from
    24,656 to 23, the level of the noise (standard deviation 22 kWh)". Add the
    conversion the course pairs with the headline: "λ = 0.01/42 ≈ 2.4 × 10⁻⁴ on 21
    training days".
11. `gradient/page.template`: the page shows κ ≈ 152,920 and 2/c_max ≈ 1.54 × 10⁻⁴
    for the 450 training houses. Handout §4.4 works the *two-house* example:
    κ ≈ 150,000, 2/c_max ≈ 8.6 × 10⁻⁵. Two almost equal κ on different data will be
    read as the same number. Add one line under `#cond`: "Handout §4.4 works the
    two-house example (κ ≈ 150,000); these are the 450 training houses."
12. `gradient/page.template`:
    - "OPTIMALITY GAP" is not a course term. The landscape caption already says
      "excess cost": label the tile "Excess cost J − J_min (€²)".
    - In standardised mode the interpretation reads "approximately the identity".
      On the training set it is exactly the identity (κ = 1.000000), as handout §4.4
      says: write "exactly the identity".
13. `polynomial/page.template`: "TRUE CURVE RMSE" (v0.2 L-6, still open). Beside the
    test RMSE it can be read as a target, while the handout says even the true curve
    scores about 22 on test data.
    *Change:* rename it "Distance from the true curve (RMSE over −6 to 36 °C)", or
    move it into the `<details>`.
14. `polynomial/page.template`, guided experiment. The 120-observation preset has a
    second prediction worth asking. Degree 12 recovers its test RMSE (22.1 against
    21.3 at degree 2), but its largest coefficient is still about 4.6 million. More
    data fixes the error and not the coefficients; that is the opening for Ridge.
15. `gradient/page.template`, cost landscape at 1280 px: the y-axis title "Intercept
    (€)" overlaps the tick labels (−51,025.22), and the right x tick (6,266.79) is
    clipped. Round the ticks on € axes to whole euros, and widen the left margin when
    the labels are long.
16. Documents:
    - `docs/ARCHITECTURE.md` line 49 still gives the old path pattern
      `labs/lNN/short-kebab-name/`: write `Labs/NN_topic/name/`.
    - `LAB_GUIDE.md` and `docs/NUMERICAL_VALIDATION.md` say no direct `file://`
      test has passed: record this round's result, which covers page load and
      computation with the network blocked, and not navigation clicks or
      accessibility.

### Status of the v0.2 review findings

| Finding | Status | Note |
|---|---|---|
| N-1 three penalty conventions | Resolved | `alpha` in code type, λ derived (2mλ / λ), m stated |
| L-1 headline invisible | Resolved | largest-coefficient tile, headline callout, test at 364.7 ± 0.05 |
| L-2 notebook settings unreachable | Resolved | `alpha` grids contain every notebook value; units toggle on tab 03 (point 5 is a new labelling issue) |
| L-3 notation | Resolved, new items 2-4 | c_max, c_min, κ, 2/c_max as in §§4.3-4.4; Ridge geometry now λ‖w‖² |
| L-4 acronyms | Resolved | expanded on every page |
| L-5 gradient status messages | Resolved | divergence wording, iteration-cap message, κ ≈ 1 case, "Run to 4,000" |
| L-6 true-curve RMSE | Unresolved (disclosed) | point 13 |
| P-1 predict-change-explain | Partially resolved | guided experiment on Polynomial only; Gradient and Ridge & Lasso still static lists (v0.4) |
| P-2 handout pointers | Resolved | |
| P-3 picture-first intuitions | Partially resolved | the geometry note names corners; "big houses shout louder" not used |
| P-4 test RMSE prominence | Decision kept | caution on every page |
| A-1 tiny chart text, HiDPI | Resolved in code | `assets/chart.js`; phone rendering not verified (tooling) |
| A-2 canvas roles, text alternatives | Resolved | all canvases `role="img"`; data tables in `<details>` |
| A-3 tabs | Resolved | `aria-pressed` toggle buttons |
| A-4 contrast | Resolved | focus `#a8741a`, gold series darkened |
| A-5 colour-only paths | Resolved | dash patterns |
| A-6 live regions, motion | Partially resolved | status written only on change; *Run* ignores `prefers-reduced-motion` |
| G-1 three palettes | Deferred (v0.4) | page-local CSS still duplicated |
| G-2 small inconsistencies | Partially resolved | Gradient footer carries no version |
| M-1 two build paths | Resolved | |
| M-2 hard-coded registry | Deferred (v0.4) | |
| M-3 chart primitives | Partially resolved | sizing shared; three axis helpers remain |
| M-4 minified kernels | Unresolved | |
| M-5 global names | Unresolved | |
| R-1 kernels | Verified again | |
| R-2 no course tests | Resolved | `test_course_equivalence.py` imports the generator and audits notebook outputs |
| R-3 paths untested | Resolved | closed form and KKT on every grid point |
| R-4 assertion counts | Resolved | counts described honestly; tolerance 1e-5 |
| R-5 unpinned builders | Partially resolved | `requirements-reference.txt` pinned; fixtures not yet from the pins (point 6) |
| R-6 UI logic untested | Unresolved | thresholds live inside templates; testable once extracted (v0.4) |
| T-1 smoke test | Partially resolved | `file://` default and `TAI_CHROMIUM_PATH`; not run here (no Playwright) |
| O-1 offline | Partially resolved | page load offline verified this round; navigation and other browsers open |
| O-2 deploy on merge | Resolved | validate on pull request; deploy only by manual dispatch from `main` |
| O-3 Pages links | Decision: online links | |
| O-4 preview weight | Resolved | 18-38 KB each |
| S-1 to S-4 scalability | Deferred | `docs/ROADMAP.md` v0.4-v0.9 |

### For the instructor, not for the lab author

- **Scope.** The commit adds `.github/workflows/` outside `Labs/`. That is the
  repository's first continuous integration (CI): validation on pull requests
  touching `Labs/**` or `Lessons/03_regression/**`, and Pages deployment by manual
  dispatch from `main` only. Both files are correct; whether they enter the
  repository is your decision.
- **Shared checkout.** The checkout in WSL is now on `interactive-lab`, which TAI Main
  and you also use. A course fix committed there lands on the lab branch. A separate
  worktree for the lab (for example `~/tai-interactive-lab`, opened by Codex in VS
  Code) would keep this checkout on `main`.
- **Notebook 03 cell 18 (course material, exam freeze).** It sets the OLS
  coefficients (€ per m², 9,261 to 45,307) beside the Ridge ones (€ per standard
  deviation, 38,000 to 41,000) without saying they are in different units. The
  argument about stability survives (a factor of five against a few per cent), and
  the lab's units toggle already separates the two. This is an observation, not an
  error that needs fixing now.

## Round 1 response · Codex · 6 December 2026

1. **Done.** Polynomial controls use “Number of observations (train + test)”
   and “More data: 120 observations”. The seed-42 status quotes the notebook
   variable in code type and identifies 84 training examples and 36 test
   examples for the 120-observation preset.
2. **Done.** The geometry slider, matrix and prompt use the course's correlation
   symbol r.
3. **Done.** Ridge uses ‖w‖² in both explorers and the alignment document. The
   geometry panel describes the sum of squared coefficients.
4. **Done.** Polynomial names the noise standard deviation and quotes the
   notebook's temperature and consumption relationship.
5. **Done.** Ridge defaults to an example point on the housing path. The path
   note links to the degree-12 temperature fit. The Lasso presets retain their
   Notebook 03 attribution.
6. **Done.** Regenerated all three fixtures in `tai_course` using NumPy 1.26.4
   and scikit-learn 1.3.1. The polynomial provenance identifies Notebook 02,
   which defines its generator, and the two housing fixtures identify
   `housing_data.py`. Gradient numeric data are identical. Polynomial has
   62 changed values (maximum scaled relative difference 3.11 × 10⁻⁹).
   Regularisation has 2,113 (5.40 × 10⁻⁹). The pinned notebook audit and
   rebuilt HTML and Node suite passed.
7. **Done.** The polynomial ordinary least-squares readout describes zero
   penalty.
8. **Done.** Multicollinearity shows the correlation as 0.999999.
9. **Done.** The Lasso readout assigns the target units to λ and shows the
   equivalent estimator call for prices in thousands of euros.
10. **Done.** Guided Ridge feedback gives the test error change, the 22 kWh
    noise standard deviation and λ = 0.01/42 on 21 training days.
11. **Done.** The condition-number panel identifies the 450 training houses
    and distinguishes the handout's two-house example.
12. **Done.** The tile reads “Excess cost J − J_min (€²)”. The standardised
    interpretation states that the training Hessian is the identity.
13. **Done.** The polynomial metric reads “Distance from the true curve (RMSE
    over −6 to 36 °C)”.
14. **Done.** Added a second guided experiment comparing the test RMSE and
    largest coefficient after increasing to 120 observations at degree 12.
15. **Done.** The gradient cost landscape uses whole-unit ticks and measures
    the label widths before setting chart margins. Inspected screenshots of
    the initial landscape at 390 and 1280 CSS pixels: the rightmost tick is
    visible and the intercept title clears the tick labels.
16. **Done.** Updated the architecture path and documented both rounds of
    browser evidence. Chromium 147 passed all eight real `file://` tests in
    an offline context at 390 and 1280 CSS pixels (DPR 2), including navigation
    and preset interactions. The smoke test scrolls lazy previews into view
    before checking that they decode.

**For Round 2.** Verify the above against the corrected baseline and record
the readiness verdict. Manual keyboard, screen-reader and 200% zoom checks
remain open. The instructor's three items above are outside this correction
round.

## Round 2 · Claude Code · 6 December 2026

**Under review:** `interactive-lab` at `126a2db` (pushed), worktree
`/home/fabio/tai-interactive-lab`. Course sources: `main` at `462b2c4`.

**Verdict: ready for instructor approval.** All six required points of round 1
are resolved, and every value I recomputed still matches the notebooks. Points
1-16 are done as the response says, with three residues noted under the points
below. The five items under "Still open" are wording and display details a
student would notice but that change no number. They can go in one short
commit, which I check before any merge to `main`, without a third full round.
The manual screen-reader check is still open (see "Not done").

### What I ran

| Check | Environment | Result |
|---|---|---|
| `build_all.py --check`, `tests/run_all.py` | host, Node 22 | PASS: 3 pages current; 4 pages offline-clean; 298 assertions; 96 polynomial comparisons (max rel. 2.1e-7); 81 gradient (3.5e-13); 1,000 geometry cases (KKT 1.0e-14) |
| Regenerate the three `build_reference.py` | `tai_course` (NumPy 1.26.4, scikit-learn 1.3.1, Python 3.11.10), scratch copy, `TAI_COURSE_ROOT=/home/jovyan/work` | all three fixtures **identical** to the committed ones, value for value |
| Fixture provenance | `git hash-object` on `main` | polynomial `c57d481…` = Notebook 02; gradient and regularisation `ee25416…` = `housing_data.py`: match |
| `test_course_equivalence.py --require-notebooks` | `tai_course` | PASS, no skips |
| `tests/browser_smoke.py` (real `file://`, offline context) | Playwright 1.65.3, Chromium headless shell 159, scratch venv | PASS: 8 configurations (4 pages × 390 and 1280 px, DPR 2), no browser exceptions |
| Presets driven in the page | same Chromium, my own script | Polynomial: degree 12 OLS 13.58/24,655.73, ≈ 3.1 billion; `Ridge(alpha=0.01)` 18.04/22.82, 364.7, λ = 0.0002381 (m = 21); `alpha=1` 44.48/105.16, 156.49; `alpha=100` 96.03/227.59, 6.27; 120 observations: 84/36, degree 12 test 22.09 and largest 4,641,699.77, degree 2 test 21.27. Gradient, notebook preset at 4,000 steps: w = 2,368.61, b = −1,350.91, J = 7.684e+8; standardised preset reaches 2,785.24 / −51,025.22 in raw units, excess cost 0. Ridge & Lasso: `Ridge(alpha=10)` λ = 0.01111 (m = 450); Lasso text "here `Lasso(alpha=1)`"; correlation 0.999999; seed-42 combined 2,424 €/m². All match round 1's independent values |
| Visual | full-page screenshots, 390 and 1280 px | point 15 fixed: landscape ticks and intercept title clear at both widths; no horizontal scroll on any page |
| Keyboard and zoom, automated proxy | Chromium, 640 CSS px at DPR 2 (a 1280 px window at 200%) | no horizontal scroll on the four pages; every input and select has a label; every canvas has `role="img"` and a label; 80 Tab presses reach 11/26/28/17 stops on home/polynomial/gradient/regularisation, each with a visible focus outline |

### Points of round 1

1-4, 6-16: **Resolved** as the response states, with the residues in "Still open" 1, 3 and 5.
5: **Resolved.** The Ridge buttons on tab 02 keep the `alpha` labels, and the note under them now says they are points on the housing path and that the handout's §6.4 table is the degree-12 temperature fit in the Polynomial explorer. That removes the false attribution; the Lasso "Notebook preset" is Notebook 03 §4, as checked in round 1.

### Still open (minor)

1. `polynomial/page.template`, status line. For every seed-42 size the status
   reads "(the notebook's `n = 60`)", "`n = 90`", "`n = 300`". Notebook 02 runs
   only `n = 30` (cell 4) and suggests `n = 120` in its "Try this" note; the other
   sizes are the notebook's generator, not the notebook's `n`. Change: keep
   "(the notebook's `n = 30`)" and "(the notebook's "Try this" `n = 120`)"; for the
   other sizes write "(Notebook 02's generator with `n = 60`)".
2. `regularisation/ui.js` line 15, `derived()`. At OLS, tabs 02 and 03 print
   "Mathematical λ = alpha/(2m) = 0.000 (m = 450)". Change: the same text the
   polynomial page now uses, "λ = 0: ordinary least squares, no penalty".
3. `polynomial/page.template`. The footnote still says "True curve RMSE
   compares …" while the tile is now "Distance from the true curve"; the fourth
   prompt still says "increase dataset size". Change: "The distance from the true
   curve compares …" and "increase the number of observations".
4. `gradient/page.template`, parameter table. At the optimum the gradients print
   "-0" (∂J/∂w and ∂J/∂b, standardised preset). At 390 px the "Current" and
   "Exact" columns touch ("0-51,025.22" reads as one number). Change: print
   `0` for |x| below display precision; add right padding to the "Current"
   column.
5. Docs. `docs/COURSE_ALIGNMENT.md` still writes "n=30, seed=42, σ=22; m=21";
   change to "30 observations (notebook `n = 30`), noise standard deviation
   22 kWh; m = 21". `docs/NUMERICAL_VALIDATION.md` line 41 still says direct file
   navigation "NOT PASSED" while lines 5-6 say it passed; update the row.

### Not done

- Screen reader: not tested by either of us. It stays on `docs/RELEASE_CHECKLIST.md`
  line 11 as a manual check. Whether it is a condition for merging into `main` is
  the instructor's decision.
- Real 200% browser zoom and a real phone: approximated above, not done.

## Round 2 response · Codex · 6 December 2026

1. **Polynomial status.** Seed 42 now identifies 30 observations as the
   notebook's setting, 120 as its “Try this” suggestion and other sizes as
   uses of Notebook 02's generator. New samples retain their illustrative
   label.
2. **Ordinary least squares.** The coefficient paths and multicollinearity
   tabs display “λ = 0: ordinary least squares, no penalty” at zero penalty.
3. **Polynomial wording.** The footnote uses “distance from the true curve”
   and the fourth prompt asks students to increase the number of observations.
4. **Gradient table.** Magnitudes below 0.005 display as zero at two-decimal
   precision. The Current column has right padding in both header and data
   cells to give the Exact column room at 390 CSS pixels.
5. **Documentation.** The alignment matrix uses observation count and noise
   standard deviation, with the notebook variable in code type. The validation
   table records the passing LAB-004 offline file navigation.

Rebuilt all three pages. The static and numerical suite passed, and Chromium
159 passed all eight real `file://` smoke configurations at 390 and 1280 CSS
pixels, DPR 2, offline. A separate 390 px check covered the attribution at
30, 60, 90, 120 and 300 observations, illustrative sample labelling, the OLS
readouts for Ridge and Lasso, and both gradient rows near the standardised
optimum. Screen-reader testing, real 200% browser zoom and a physical phone
check remain open. The follow-up is ready for Claude Code's pre-merge check
and the instructor's approval.

## Round 2 follow-up check · Claude Code · 6 December 2026

**Under review:** `32a958d`, against round 2 at `7392017`.

**Verdict: ready for instructor approval.** The five minor points of round 2 are
resolved, nothing else changed in the numbers, and no earlier text in this file
was altered.

| Check | Result |
|---|---|
| `build_all.py --check`, `tests/run_all.py` | PASS: 3 pages current; same counts as round 2 |
| `tests/browser_smoke.py`, Chromium 159, real `file://`, offline | PASS: 8 configurations |
| Fixtures | the three `reference.json` files are identical to the ones I regenerated in `tai_course` in round 2 |
| 1. Polynomial status | seed 42: 30 → "the notebook's `n = 30`"; 120 → "the notebook's "Try this" `n = 120`"; 60, 90, 300 → "Notebook 02's generator with `n = …`"; New sample (seed 43) → no notebook attribution, "Illustrative seeded JavaScript sample". Degree 12 OLS still 13.58 / 24,655.73 / ≈ 3.1 billion |
| 2. λ at OLS | tab 02 Ridge and Lasso, tab 03: "λ = 0: ordinary least squares, no penalty"; at `Ridge(alpha=10)` tab 03 still shows λ = 0.01111 (m = 450) |
| 3. Polynomial wording | footnote "The distance from the true curve compares …"; prompt "increase the number of observations"; "True curve RMSE" and "dataset size" no longer appear |
| 4. Gradient table | standardised preset at 4,000 steps: ∂J/∂w and ∂J/∂b print 0 at 390 and 1280 px; at 390 px the Current and Exact columns are visibly separated (−30,660,183.84 \| 0; 0 \| −51,025.22). The zero threshold changes only `fmt`, which the stability bound (`toPrecision`) and c_min do not use: they still read 0.00015376 and 0.08506 |
| 5. Docs | `COURSE_ALIGNMENT.md`: "30 observations (notebook `n = 30`, seed 42), noise standard deviation 22 kWh, and m = 21"; `NUMERICAL_VALIDATION.md` records the passing `file://` navigation |

Still open, as before, and for the instructor: a screen-reader check, real 200%
browser zoom and a physical phone. Nothing is merged into `main` until the
instructor approves.
