# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## What this repository is

Teaching material for **Technologies for Artificial Intelligence**, a 30-hour course
(10 lessons x 3 hours) for **first-year Computer Science MSc students** at Università
degli Studi dell'Aquila. For most of them this is the **first AI/ML course**.

Instructor: Fabio Antonini — fabio.antonini.1969@gmail.com

There is no application here, no test suite and no linter. The deliverable is
markdown that is compiled into slides and handouts, plus Jupyter notebooks, shipped
to students as a public Docker image plus this repository.

### Who the audience is, and why it matters

This drives nearly every content decision, so it is worth stating plainly.

CS MSc students are **strong programmers** who have already met linear algebra and
probability. They are **not** domain scientists with their own datasets. Concretely:

- **Do not** dilute the mathematics. They can handle derivations and will find a
  purely hand-wavy treatment thin. The handouts carry the full derivations.
- **Do not** write exercises of the form "apply this to your own research data".
  They have none. Every exercise ships with a dataset.
- **Do** invest in experimental methodology. They will produce models that *look*
  like they work very quickly; without honest validation they will produce invalid
  results with great confidence. This is why Lesson 5 exists and sits mid-course.
- **Do not** spend lecture time on Python or Jupyter basics beyond a brief tour.

### Hard constraints

- **No LLM content.** Excluded by the degree programme. No transformers, no RAG, no
  agents, no API keys. Nothing in this course may require a paid service or a network
  call at runtime.
- **No Coursera / DeepLearning.AI derived material.** This repository exists partly to
  break that dependency. Do not copy in labs, figures, or slide notes from those
  courses — not even temporarily. Anything committed stays in git history.
- **Everything in English.** See below.

---

## Language

**Every course artefact is in English**: handouts, slides, notebooks, quizzes,
exercises, assessment material, README, file and folder names, commit messages and
issues.

The single exception is `Course/it/`, which holds the Italian administrative documents
the university requires (official programme, course record). Nothing else in the
repository is in Italian.

---

## The three artefacts

Every lesson produces three things with **non-overlapping** roles. Keeping them
distinct is what lets the course be rigorous without slowing the lecture down.

| Artefact | Role | Source | Built output |
|---|---|---|---|
| **Handout** (`Docs/`) | The reference text: extended narrative and **complete mathematical derivations**. Studied after the lecture. | Markdown + LaTeX | `.pdf` |
| **Slides** (`Slides/`) | The in-class skeleton: statements, intuitions, figures. **Little mathematics.** | Markdown | `.pptx` + `.pdf` |
| **Notebook** (`Notebooks/`) | The implementation: code that makes operational what the handout proves. | Jupyter | — |

Plus `Quizzes/` (self-check), `Exercises/` (assessed homework) and
`Resources/` (supplementary reading, not examinable - see below).

**The concepts index** (`Docs/{topic}_concepts.md`) is the fourth, and it earns its
place by doing a job none of the three does: it is a **map, not a summary**. Each
entry is a term, two or three lines saying what it means, and a pointer to the
handout section that treats it. The handout's own closing `## Summary` collects the
*findings*; this collects the *vocabulary*, for a student hunting their way back into
the text or checking before an exercise that there is no word they could not define.

**It carries no numbers, deliberately.** Every figure in this course is gated -
`worked_examples.py` recomputes it, `verify_lesson.py` checks it against the lesson
that owns it. A prose
file full of numbers would be one more place a figure can drift with nothing
watching. With no numbers in it there is nothing to drift. What it does carry is a
section pointer per entry, and `verify_lesson.check_concept_pointers` fails a lesson
whose index points at a section its handout does not have.

**The commentary** (`Docs/{topic}_commentary.md`) is a fifth, written for every
lesson - lessons 1 and 2 since 8 October 2026, the others as each is studied: a slide-by-slide companion in a second voice, with the
questions each slide tends to raise answered under it. It grows out of the
instructor's study of the lesson and an independent review of it (below),
rewritten for students; it is not
examinable and adds nothing the handout and notebooks do not already carry. It
takes the place of the Italian translation of the handout, which stopped being
produced on 8 October 2026: the existing `Review/dispensa_it.md` files are kept, no
longer updated, and deleted when the course ends. Two rules keep it honest. Its figures are the lesson's own `Figures/`,
never screenshots of slides. And it is gated: `verify_lesson.check_commentary`
fails a number it cannot find in the handout, the deck or a notebook output unless
the file's `numbers-not-from-data` comment lists it with a reason, and its worked
examples are computed by `Docs/commentary_examples.py`, which the verifier runs.
And every slide section **opens with a short explanation of the slide** - what it
says, why it is there, the number on it with its source - before any question:
a student reading the commentary instead of the lecture must not find a slide
covered only by the questions someone asked about it. Lesson 4's first version
missed this on 23 of 62 slides (29 October 2026).
Every worked example, in the commentary and in the handout, shows its working:
the formula in each column header, the substitution in each cell, an average
written as its sum divided by m, a rule stated before it is used, then a line on
what the numbers mean. A number a reader cannot recompute from the page is one
they cannot check.

**How a lesson is studied, since lesson 4 (24 October 2026).** Until then each
lesson was studied in a ChatGPT session on an uploaded copy of the deck, which went
stale with every fix. Now the study happens in four steps, and the order is what keeps the
reviewer independent:

1. **The instructor studies slides and handout with Claude Code**, on the files as
   they stand. No commentary is written first, so the questions are the
   instructor's own and not prompted by a draft.
2. **Every question is logged** in `Lessons/NN_*/Review/lN-study-questions.md`
   (gitignored): slide, question, answer, and what changed - with its commit - or
   "no change". Fixes to slides, notes, handout or notebooks go through build,
   `verify_lesson.py` and commit as usual.
3. **The final material goes to ChatGPT once, for a review.** It reads what the
   students will read, and it did not write it. Each finding from the shared session
   is checked against the files before anything is changed, and the instructor
   decides which changes are made.
4. **Claude writes the commentary** from both sources - the logged questions and the
   review - under the rules above.

### No calendar dates in a lesson

Dates live in `Course/SCHEDULE.md` and nowhere else. A lesson's front matter reads
"Lesson N · academic year 2026/27"; homework is "discussed at the start of the next
lesson", with no date, weekday or lesson number; a content bridge names the lesson
("lesson 10 starts from this finding"). Historical dates stay. Decided on 26 November
2026, after two calendar shifts in one month each cost a pass over seven lessons;
`verify_lesson.check_no_calendar_dates` keeps them out.

### Every lesson fills three hours, and every lesson sets homework

Two non-negotiables.

**Three hours of material.** Each lesson runs 3 hours, and the material must actually
fill it. Every handout opens with a **lesson plan table** budgeting the time across
segments — lecture, notebook work, break, discussion — summing to 180 minutes. Write
the plan first and use it to size the content; a lesson that runs out after 100
minutes has been under-built, and one that needs 240 has to be cut.

Reckon on roughly **25-30 slides per hour** of lecture, and **20-30 minutes per
notebook** worked through live. Three notebooks of substance is a normal lesson.

**Homework, every time.** Every lesson ends by setting an exercise from
`Exercises/`, and the next lesson opens by discussing it. Nothing is collected and
nothing is marked week by week: the exercises are assessed once, at the exam, where
**one of the exercises set is drawn and the student talks through their own notebook**. That is
what makes them non-negotiable rather than a marking deadline.

**The exercises are the whole assessment.** In 2026/27 eight are set (1-7 and 9; lessons 8
and 10 may not be taught, and the course leader was told). Settled with the degree programme's
course leader on 12 September 2026: there is no written paper and no final project.
Everything the course examines, it examines through a student's own exercise
notebook, which is why each one must ship with its data, be workable in two to three
hours, and be written so that the *reasoning* lands in markdown cells rather than
only in code. Announce the exercise on the last slide, say when it is discussed, and
write the opening of the next lesson as a discussion — never as a collection or a
hand-back.

**Never put a full derivation on a slide.** That is the whole reason the handout
exists. In class you show the result and why it matters; the proof is read afterwards.

### Deadlines differ by artefact

Slides and notebooks must exist **on the Friday of the lesson**. The handout is
post-lecture study material and may land **by the following Monday**. Use that slack —
it is what makes ten mathematically serious handouts feasible part-time.

---

## Repository layout

```
Course/            SYLLABUS.md, SCHEDULE.md, PREREQUISITES.md, template.pptx, Setup/
Lessons/NN_topic/  Docs/ Slides/ Notebooks/ Quizzes/ Exercises/ Figures/ Resources/
Assessment/        Exam/ Exercises/
Consolidation/     00_the_scikit_learn_api.ipynb, the API atoms every lesson leans on, and consolidation_guide.md;
                   Workshop/, a two-hour in-class workshop, built but not scheduled (dropped 30 Oct 2026)

tools/             build.py, verify_lesson.py, check_code_blocks.py, make_template.py, postprocess_pptx.py, render_math.py, release.py
```

`Resources/` holds the supplementary reading described below. Every folder in the
layout is present in every lesson, with no exceptions.

The layout is **uniform with no exceptions**. The previous course repository drifted
into five naming schemes and two parallel slide formats; that is the specific failure
this rule prevents.

### Naming

| Artefact | Pattern | Example |
|---|---|---|
| Lesson folder | `{NN}_{topic_snake_case}` | `03_regression` |
| Handout | `{topic_snake_case}.md` | `regression.md` |
| Concepts index | `{topic_snake_case}_concepts.md` | `regression_concepts.md` |
| Commentary | `{topic_snake_case}_commentary.md` | `regression_commentary.md` |
| Notebook guide | `Notebooks/notebook_guide.md` | what each notebook shows, and its two-minute version |
| Atoms | `Notebooks/atoms.ipynb` | the lesson's predict-then-run atoms; each "Notebook N, live" slide names the ones that can replace it |
| Slides | `{topic_snake_case}_slides.md` | `regression_slides.md` |
| Notebook | `{NN}_{topic_snake_case}.ipynb` | `01_gradient_descent_from_scratch.ipynb` |
| Quiz | `{TopicName}-Quiz.ipynb` | `Regression-Quiz.ipynb` |
| Exercise | `{NN}_{topic_snake_case}.md` | `01_fit_and_diagnose.md` |

---

## Where the work happens

**The working copy lives in WSL**, at `/home/fabio/technologies-for-artificial-intelligence`,
and every build runs there. Not a preference — three concrete reasons:

- **It is the only environment with a complete toolchain.** pandoc, LibreOffice and a
  working TeX Live. The MiKTeX install on the Windows side refuses to run, so handout
  PDFs cannot be produced there at all.
- **It is outside OneDrive.** A git repository inside a synced folder is a known way to
  corrupt an index, and it has already produced file locks that blocked a `git reset`.
- **Native ext4**, so git and notebook I/O are fast and there is no CRLF churn.

Edit from Windows if you prefer: VS Code opens the tree directly over Remote-WSL, and
Explorer reaches it at `\\wsl.localhost\Ubuntu-24.04\home\fabio\...`. There is no
second checkout to keep in step.

Python lives in `.venv/` there (Ubuntu 24.04 refuses system-wide pip installs), so
prefix commands with `.venv/bin/python`. Docker Compose is run from that directory too,
which is what makes the container serve this copy.

**Regenerate figures in one environment only — the container.** matplotlib versions
differ between host, WSL and image, so the same plot produces different bytes in each
and every notebook run shows up as a diff.

---

## Commands

### Build slides and handouts

```bash
python tools/build.py          # everything
python tools/build.py 03       # one lesson
python tools/build.py --no-pdf # slides only, skip PDFs
```

Slides are written in markdown and converted with **pandoc** against
`Course/template.pptx`, which carries the university identity. The resulting `.pptx`
has **native editable text**, real tables and **OMML equations**, so it can be tweaked
in PowerPoint before a lecture.

Handout PDFs need a working LaTeX engine. If none is available the script says so and
still builds the slides; the markdown sources render with full math on GitHub anyway.

Latin Modern has no Greek letters, sub- or superscript digits or many operators as text:
written as plain Unicode outside `$...$` they used to vanish from the PDF without a
word. `tools/pdf_header.tex` maps each to its mathematics for every handout-style PDF,
and the build prints a warning naming any new character the font cannot print.

Rebuild the template only when the visual identity changes:

```bash
python tools/make_template.py
```

### Building a lesson with subagents

The procedure is the `new-lesson` skill: `.claude/skills/new-lesson/SKILL.md`
carries the phases as steps to walk, the four subagent briefs written out, and a
detector that reads which phase a lesson is in off the filesystem, so one
interrupted halfway is resumed from the files rather than from memory. What
follows is why the order is what it is; the skill is how to execute it.

The order matters more than the parallelism, and it is not the obvious one.

**Phase A — sequential, main agent. Data and notebooks.** Design the synthetic
dataset with published truth, write the notebooks, **execute them**, and
recalibrate until the numbers tell the story the lesson needs. Produces:
verified numbers, and every figure.

**Phase B — sequential, main agent. The handout.** Written against the executed
numbers, with the figures embedded, plus `Docs/worked_examples.py`.

**Phase C — parallel, three subagents. Slides, quiz, exercise.** Each receives
the finished handout, the notebook outputs, this file, and the previous lesson
as an example of register. These three are genuinely independent of one another.

**Phase D — executable review.** `verify_lesson.py NN --run`, then the built
PDFs opened and looked at.

**Why the notebooks come first, and are not delegated.** The numbers are
*discovered* by running code, not transcribed. Writing prose before executing
produced a wrong figure four times over lessons 3 to 5 — "about 2,600" when the
fit gave 2,785; overfitting invisible at 84 training points; Lasso penalties out
by a factor of a thousand; two learning curves that looked identical. A handout
written first must invent its numbers, and then either the notebooks contradict
it or, worse, they are made to agree with it.

**Why the review must execute rather than read.** The one arithmetic error that
reached a built PDF survived being written, reviewed, rewritten by a separate
agent, and audited across all 113 equations — because every number downstream of
it was correctly derived from the wrong one. A reviewing agent finds plausible
work plausible. Only recomputation from the raw inputs caught it.

**Exercise solutions.** Generate a worked solution for each exercise, keep it
out of the repository, and never commit it.

### Name the predictable mistakes

Every lesson states, in the handout or the notes, **what students will get wrong
and why the wrong answer is reasonable**. That second half is what makes it
useful: "most will say mean imputation is free, and the reasoning is sound as far
as it goes — the mean is unbiased" tells whoever is teaching where to pause, and
tells the student their instinct was not stupid.

A list of correct answers is worth less than one well-understood misconception.

### One number per lesson worth remembering

Pick a single figure that carries the lesson's argument, quote it on a slide, and
repeat it at the close. Derivations fade; a number that surprised someone does
not.

The ones so far:

| Lesson | The number |
|---|---|
| 1 | **77%** accuracy on coin-flip labels, from leakage alone |
| 2 | **94 of 128** imputed rows borrowed a value from the test set |
| 3 | **365** — `Ridge(alpha=0.01)` reduces the largest coefficient from approximately 3.1 billion to 365 |
| 4 | **96.20%** accuracy from a model that finds none of the 76 failures |
| 5 | **0.885 to 1.000** — 200 legitimate splits of the same data, one of them reporting a perfect classifier |
| 6 | **0.613 to 0.947** — a linear model stuck exactly at the baseline where a kernel reaches the noise ceiling |
| 7 | **54%** of a random forest's importance landed on 20 columns of pure noise |
| 8 | **37 of 40** disguised accounts caught by reconstruction error, invisible on any 2-D picture of all eight columns |
| 9 | **39 against 2.8** — what one hidden layer is worth on the sensor acceptance test and on the handwritten digits: a great deal when inputs act together, little when a weighted sum of them already does the work |
| 10 | **0.857 to 0.462** — a dense network's accuracy when the defect it learned in the top band of the die is moved to the bottom half; a convolutional one goes 0.980 to 0.985 |

### Expand every acronym on first use

Write the words, then the abbreviation in brackets, every time a term first
appears in a document: mean squared error (MSE), missing completely at random
(MCAR), interquartile range (IQR), area under the curve (AUC).

This audience is new to the field, and an unexplained acronym is a silent stop:
the reader either guesses or loses the sentence. Repeat the expansion in each
artefact — a student reading only the slides has not seen the handout.

### Shared notation

The same symbol means the same thing in every lesson. This table is the
authority; check it before introducing a letter.

| Symbol | Meaning | Where it appears |
|---|---|---|
| $x$, $X$ | one input, the design matrix | throughout |
| $y$, $\hat{y}$ | true target, prediction | throughout |
| $w$, $b$ | coefficients, intercept | 3, 4, 9 |
| $\theta$ | all parameters together, intercept included | 3 |
| $m$ | number of examples | throughout |
| $n$ | number of features | throughout |
| $\alpha$ | **learning rate**, and nothing else | 3, 9 |
| $\lambda$ | **regularisation strength**: $J + \lambda\lVert w\rVert^2$ (Ridge), $J + \lambda\lVert w\rVert_1$ (Lasso), with $J = \text{SSE}/(2m)$ in lesson 3. scikit-learn's argument `alpha` (code type, never the symbol $\alpha$) is **not** $\lambda$: `Ridge` takes `alpha` $= 2m\lambda$, `Lasso` takes `alpha` $= \lambda$. Experiments are quoted by the `alpha` they pass. `C` (lessons 4, 6) runs opposite to $\lambda$; any exact conversion names its loss normalisation | 3, 4, 6, 9 |
| $J$ | the cost being minimised | throughout |
| $L$ | the loss on a single example | 1, 3, 4 |
| $\mathcal{D}$ | the unknown data distribution | 1, 5 |
| $R$, $\hat{R}$ | expected risk, empirical risk | 1, 5 |

Lesson 3 originally used $\alpha$ for both the learning rate and the penalty, a
few pages apart. That is the failure this table exists to prevent. Until 27 November
2026 the course also wrote "`Ridge(alpha=0.01)` is $\lambda = 0.01$", which is false for
the cost $J$ it defines (the factor is $2m$); `Course/regularisation_notation_note.md`
is the clarification prepared for students.

### Intuition comes before the symbols

**No derivation starts cold.** Before the notation appears, say in plain language
what is about to happen and why anyone would expect it — a sentence or two that a
student could repeat to a friend without writing anything down.

The order is always: *what we are trying to do* → *why this approach is natural*
→ *the mathematics* → *what the result means in the units of the problem*.

Some that work in this course:

- **The normal equation** is the shadow of the target on the space the features
  can reach. The residual is what is left over, and it is perpendicular, because
  anything else would mean part of the error still lay in a direction the model
  could have used.
- **The gradient** is a weighted vote: each example pulls a coefficient in
  proportion to how wrong it was *and* how large that feature was for it. Big
  houses shout louder about the price of floor space.
- **Ridge versus Lasso** is a disc versus a diamond. Corners sit on the axes,
  and a corner is where a coefficient is exactly zero, so the shape with corners
  is the one that produces zeros.
- **The condition number** is how stretched the valley is. One step size has to
  serve every direction, so the steep direction sets the limit and the shallow
  one crawls.

A student who has the picture can rebuild the algebra. A student who has only the
algebra has nothing to fall back on when it does not apply.

### Every general statement earns a concrete example

A derivation or a rule that stays abstract is one students can follow and not
use. **Every handout section states its result and then works it through with
actual numbers**, and the slides carry the numbers rather than only the claim.

Concretely:

- After a derivation, substitute real values from the lesson's dataset and
  compute the answer. "Mean imputation attenuates correlation by the square
  root of one minus the missing fraction" becomes "age is 8% missing, so
  0.96 - negligible; at 40% it is 0.77, which erases a quarter of the
  relationship".
- Prefer an example the students can check against the notebook output, so the
  handout and the code corroborate each other.
- On slides, quote the number. A slide that says "scaling matters" is weaker
  than one that says "tenure runs 0-70, charges 15-150, and the condition
  number is what sets the iteration count".
- Where a method has a failure mode, show it happening on data rather than
  describing it. Lesson 1's 77% accuracy on coin-flip labels does more than a
  paragraph about leakage would.

### The handout carries the slides' figures

**Every figure that appears on a slide appears in the reading material too** —
the handout, or `Resources/` where that is the document telling the story.
Equation images are the exception: the handout renders real LaTeX.

The reason is what a handout is *for*. It is read after the lecture, when the
projected figures are gone, and for most of this course it was the one artefact
with no picture in it at all: 0 figures against 80 across the decks.

Each one gets a caption in italics saying **what to look at**. A figure a reader
has to decode unaided is decoration.

`tools/verify_lesson.py` enforces both halves — that the figure is referenced,
and that it actually reached the PDF. The second check exists because pandoc
drops an image it cannot find without a word of complaint and still exits zero.

### Every lesson has a `Resources/` folder

No longer optional. One supplementary document per lesson: material that is
**transversal rather than deeper** — applications, legal constraints,
consequences, history — explicitly not examinable, and useful for widening the
view rather than passing the exam.

The five written so far: the history of AI; where data comes from and what it
costs, under the GDPR; where linear models still win, and regression to the mean
as a reasoning trap; classifying people, and the fairness impossibility result;
the replication crisis and machine learning's version of it.

Each opens by saying it is not examinable and stating a reading time.

### Verify before it reaches a student

**A lesson is not finished when it builds. It is finished when
`tools/verify_lesson.py` passes on it.**

```bash
python tools/verify_lesson.py 06          # the mechanical checks, seconds
python tools/verify_lesson.py 06 --run    # also executes every notebook
python tools/verify_lesson.py             # every lesson
```

Run it as the last step of every lesson, before the commit. It exits non-zero
when something is wrong, so it can gate one.

The checks are in two groups, and the distinction matters more than the list.

**Mechanical, and automatic.** Every call in a printed code block bound against
the real signature, in the container; notebooks that carry no stored tracebacks and
have been re-run since their last edit; pinned versions that match what the
image actually ships; every referenced figure present, every generated figure
reproducible from a notebook or `make_figures.py`, no orphaned equation images;
inline maths that survives the Unicode conversion; no empty or untitled slides;
speaker notes on every content slide; a lesson plan summing to 180 minutes and
citing slides that exist; acronyms expanded on first use in each artefact - on
the slide body, not only in the notes; every scikit-learn name a notebook calls
shown on a slide; cross-references that resolve; and a number one lesson quotes
from another still matching what that lesson says.

**Arithmetic, and yours to write.** Every lesson carries
`Docs/worked_examples.py`, which recomputes each number the handout works out by
hand and asserts it against what the handout prints. The verifier discovers and
runs it; a lesson without one is reported as incomplete.

**The rule that makes it worth anything:** each check must reach the handout's
figure by a route that does not reuse the handout's intermediate values. Start
again from the raw inputs. Where a second method exists — the normal equation
against $S_{xy}/S_{xx}$, a formula against a simulation — use both.

That rule is not fastidiousness. Section 3.2 of lesson 3 once printed 165,200
where the three houses give 165,600, and **every figure after it was derived
correctly from the wrong one**: the determinant, the inverse, both components of
$\theta$. The example was internally consistent, read as careful work, survived
a review and a deck rewrite, and was repeated on a slide and twice in the
speaker notes. Nothing but recomputing from the three houses would have caught
it.

Three habits follow, for content the checker cannot reach:

- **A figure is checked by looking at it.** Open the built PDF. Overlapping
  annotations, a legend across a curve, an axis label cut off — none of these
  fail a test.
- **A number in prose is checked against the cell that produced it.** If the
  handout says a coefficient came out at 1.66, that digit must appear in a
  committed notebook output, not in your memory of the run.
- **Every speaker note is reread in full whenever a deck is checked.** Not a
  search for known phrases: every `::: notes` block, first slide to last, for
  undefined terms, compressed steps, numbers and the phrases built on them,
  claims missing their condition, and slide references - toolbox tables
  included. A wrong note is searched for in the handout, notebooks and quiz
  too. The six tests are `Course/LESSON_REVIEW.md` §2.10; lesson 4's pass on 19
  October 2026 found the same wrong claim in four artefacts.

### Get lesson X ready on the Friday lesson X − 1 is taught

Every check a lesson needs is done on the Friday its predecessor is taught, so
that the instructor's study of lesson X starts that Friday afternoon on material
that is already final: the gap audit below, the code anchors, the plain-language
pass of the notes and the handout. Decided on 9 October 2026, after a gap in
lesson 3 surfaced during its study rather than before it.

The gap audit: read the slide bodies with the notes closed, as a
student who has only the deck, against the eight kinds of gap in
`Course/LESSON_REVIEW.md` §2.9 - a term or metric used before it is defined, an
acronym spelled out only in the notes, a named method without its formula, a
process never stated or never shown, a step whose origin is not said, one symbol
or number for two things, a claim without its condition, and code the notebook
runs that no slide names.

The list was not written at a desk. It is what lesson 1 exposed in the three days
after it was taught, in a room, after two full reviews had passed it; run against
lesson 2 before its lecture it found eight more. The same day, write the lesson's
code anchors and add it to `ANCHORED` in `tools/verify_lesson.py`.

### Look at what you built

**Render the deck and look at it before calling a lesson finished.** Every layout
fault in lesson 1 - figures printed over text, a title shrunk to 15pt, a table split
across pages, captions growing upwards into the boxes above them - was invisible in
the markdown and obvious in the render. None would have been caught by reading the
source.

```bash
soffice --headless --convert-to pdf deck.pptx
pdftoppm -png -r 50 deck.pdf slide
```

That gives one PNG per slide. Check at minimum: the title slide, every slide carrying
a figure, and any slide with a table or a code block.

The same applies to handouts: render the first pages of the PDF rather than trusting
that the markdown implies the layout.

The build now catches the coarsest version of this by itself. A slide whose figure has
been squeezed by the text above it fails the deck, and is named:

```
deck.pptx: slide 24 'Naive Bayes: turn the question around' is too full for its figure - split it
```

It measures what the *text* costs the figure - the reference is what that figure would
get on a slide carrying nothing but its title - so the number it reports is something
an author can act on. **It does not replace looking.** Overlapping annotations, a
legend lying across a curve, an axis label that `bbox_inches="tight"` cropped away, a
figure that does not say what its caption promises: none of these fail a check, and
all four were in lesson 6's first build.

### Run the course environment

```bash
docker compose up --build
```

Then open `http://127.0.0.1:8888/lab?token=aicourse`.

The repository is bind-mounted at `/home/jovyan/work`, shadowing the snapshot baked
into the image. The `root` user plus `CHOWN_HOME`, the `Course/Setup/course_ownership.sh` hook
and the `fix-permissions` startup command exist to fix "cannot save notebook"
errors caused by host/container UID mismatch. The hook replaced `CHOWN_EXTRA` on
10 October 2026 because on macOS that variable stopped the container before
Jupyter started. **Do not simplify that away.**

### Publish the student image

```bash
python tools/release.py patch --dry-run
python tools/release.py patch
```

`VERSION` is the **single source of truth**; the script bumps it and rewrites every
version reference in the documentation. Never edit those references by hand — silent
drift between the README and the student quickstart is precisely what went wrong in
the previous repository.

The image is republished only when **dependencies** change, not per lesson. New
lessons reach students through `git pull`.

Both images are published for **linux/amd64 and linux/arm64** since v0.1.2
(10 October 2026): before that an Apple-silicon Mac ran them under emulation and
one student's container never started. The script builds from `git archive` of
HEAD, so commit the dependency change first; and every transitive dependency is
pinned, so a rebuild reproduces the published environment package for package.

---

## Conventions for content

### Notebooks

- Must run **top to bottom in a clean container**, with no API key and no manual
  setup. Datasets are either committed (small) or fetched via `sklearn`/`openml` with
  caching.
- Every figure used in the slides is **generated by a code cell** and exported to the
  lesson's `Figures/`. No screenshots, no images of unknown origin. This keeps figures
  reproducible and slides consistent with the labs.
- Setup cell opens with a commented `pip install` line carrying pinned versions.
- **A comment saying *why* before every statement a student would stop at**, in the
  lesson notebooks and in `atoms.ipynb`: which rows a step is fitted on, what a
  parameter does, what a printed number is compared with, why a shape or a sign is
  what it is. Say why, not what the code literally does; one line, two at most; none
  on plotting code. Students read the notebooks alone, and a step like a scaler fitted
  on the training rows only, or `[:, 1]` after `predict_proba`, is not obvious from
  the code. Done for every lesson by 29 December 2026 (`86dd268` on 14 December,
  lesson 8 after it); a rule since that day. Adding comments to an existing notebook
  is a comment-only change: re-run it in the container and check its outputs
  identical to the last commit. `verify_lesson.check_code_comments` fails a code cell
  of ten lines or more, figure cells aside, that carries no comment at all.
- **Commit the notebooks with their outputs.** Two reasons: the handout and the
  slides quote numbers that come from these cells, so the committed output is what
  makes those claims checkable; and a student browsing the repository on GitHub sees
  the results without running anything. The cost is diff noise, which is why figures
  are regenerated in the container only — see "Where the work happens".

### Slides markdown

`Course/slides_syntax_example.md` is the reference for every construct that survives
the pandoc conversion: title metadata, bullets, figures, tables, code blocks, inline
and display math, two-column layouts via `::: columns`, and speaker notes. Start from
it when in doubt, and rebuild it if you change the template.

**One block element per slide.** pandoc ends a slide at any block: a figure, a
display equation, a fenced `::: columns` layout. Put two on one slide and the
second lands on a new, untitled one. So a figure cannot share a slide with an
equation or a two-column block - pick the one that does more work in the room
and move the other to the handout or to a slide of its own. `tools/build.py`
warns when prose follows a block, but it cannot see the other combinations, so
check the slide count after a rebuild.

**Speaker notes are expected on every content slide.** They go in a `notes` div and
never appear on the slide itself — they surface in PowerPoint's presenter view and on
printed notes pages:

```markdown
# Gradient descent

- Update rule and intuition

::: notes
What you plan to say, the question to put to the room, and a pointer to the
handout section carrying the derivation.
:::
```

They are what lets the slide stay uncluttered while the lecture still has its thread:
the slide shows the result, the notes carry the delivery, the handout holds the proof.

### Mathematics in slides

**Do not expect LaTeX to survive as equations.** pandoc converts `$...$` into OMML that
no renderer handles: LibreOffice drops the whole slide body and PowerPoint reports
damaged content and strips it. This was verified against pandoc's own default
template, so it is not something the course template causes.

`tools/render_math.py` therefore takes the math out before pandoc runs:

- **inline** math becomes Unicode (`$x^2$` → `x²`, `$\tfrac{1}{2}$` → `½`,
  `$\frac{1}{2m}$` → `1/(2m)`) and stays editable text
- **display** math is rendered to a transparent PNG in the lesson's `Figures/`

You still write ordinary LaTeX in the source — the conversion happens on a temporary
copy, and handouts keep real LaTeX because a TeX engine renders them properly.

Three rules follow from how pandoc builds slides, and the build warns about all of
them:

- **A display equation gets its own slide.** Put one on a slide that also carries
  bullets and pandoc reaches for the two-column "Content with Caption" layout: the
  title shrinks to 15pt and left-aligns, and the equation is scaled into whatever
  height the bullets left it - in lesson 6, Bayes' rule came out *smaller than the
  body text explaining it*. Give it a slide of its own, titled with what it says.
  Lesson 6's `Distance is all it has` is the pattern.
- **Display math must be the last thing on its slide.** A block image ends the slide,
  so a sentence written after an equation lands on a new, untitled one.
- **Inline math must be Unicode-representable.** There is no image fallback inline:
  an image inside a paragraph is dropped during conversion, leaving a hole in the
  sentence. If the build says a formula has no Unicode form, simplify it, promote it
  to display position, or leave it to the handout — where it belongs anyway.

### Quizzes

Markdown cells only, no code. Each question uses this exact collapsible format:

```markdown
**1. Question text ending with a question mark?**

<details>
<summary>
    <font size='3', color='darkgreen'><b>Answer</b></font>
</summary>
    <p>
    <ul>
        <li>First point — <b>bold</b> for key terms, <code>code</code> for formulas</li>
    </ul>
    </p>
</details>
```

Numbered sequentially across the notebook; each section gets its own `##` header cell.

---

## Git conventions

- Imperative, present tense: `Add lesson 3 handout`, `Fix resource path on Windows`.
- `core.ignorecase = true` on Windows ignores case-only renames; force them with an
  explicit `git mv`.
- Generated `.pptx` and `.pdf` **are committed** — this repository is the distribution
  channel and students must not need pandoc.
- Keep it lean: the repository is copied into the Docker image.

---

## Skills

### `/new-chapter`

Generates all five artefacts for a lesson in the conventions above.

```
/new-chapter <TopicName> <NN> "<brief description>" [--refs "url1, url2"] [--depth standard|deep]
```

See `.claude/commands/new-chapter.md`. It is the main accelerator for building this
course part-time — prefer it over creating files by hand.
