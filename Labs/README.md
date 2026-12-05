# Labs — interactive applications

Interactive applications that let a student move a parameter and watch a model change:
the learning rate of gradient descent, the penalty of Ridge, k for k-NN, C and γ for an
SVM. They are supplementary, not examinable, and they replace any interactive cells in
the notebooks.

One folder per lesson, named exactly as the lesson's folder under `Lessons/`:

```
Labs/
  README.md                this file: the rules every lab follows
  03_regression/
    ...                    the application's files
    data/ or make_data.py  where every number it shows comes from
    review.md              the review rounds (see below)
```

## Rules every lab follows

1. **Offline.** It runs with no network: no CDN, no web fonts, no remote scripts, no
   API calls. Static HTML, CSS and JavaScript open directly in a browser via
   `file://`, using local relative paths for shared assets. For Python-based labs,
   use the course container with the packages already in
   `requirements.txt`. Anything that needs a new package is a dependency change and a
   new Docker image, so ask first.
2. **No LLMs, no API keys, no paid services.** The degree programme excludes them.
3. **English** throughout: interface text, comments, file names.
4. **Numbers come from the course.** Every dataset, coefficient or score a lab shows
   is produced by a script in the lab's folder from the lesson's own data generator
   (for example `Lessons/03_regression/Notebooks/` and its seeds), so it can be
   recomputed. Where a lab shows a figure the lesson also quotes (365, 3.1 billion,
   the 0.956 R², and so on), it must match the lesson exactly.
5. **The course's notation.** `CLAUDE.md` holds the table: α is the learning rate
   and nothing else; λ is the regularisation strength; scikit-learn's `alpha` is
   written in code type and is not λ (`Ridge` takes `alpha` = 2mλ, `Lasso` takes
   `alpha` = λ); m is the number of examples, n the number of features. Acronyms are
   spelled out on first use.
6. **Small.** The repository is copied into the Docker image: no videos, no large
   binaries, data generated rather than stored where possible.
7. **Say what to look at.** Each lab opens with one or two sentences saying what the
   student should try and what they should notice, the way every figure caption in
   the handouts does.

## How a review round works

1. The lab's author writes or changes files in `Labs/NN_topic/`.
2. The reviewer runs the lab, recomputes its numbers from the course data and checks
   it against the lesson, then appends a dated block to `Labs/NN_topic/review.md`:
   numbered points, each naming the file, what is wrong, and what to change.
3. The author applies the points and answers in the same file, under that block,
   point by point: done, or not done and why.
4. Repeat until the reviewer's block says the lab is ready.

`review.md` is append-only: earlier rounds stay, so the reasoning behind every change
can be read later.

## Publication

Development candidates and review rounds may be committed to `interactive-lab`.
Only versions that have passed independent review and received instructor approval
may be merged into `main`. Once approved, a lab is linked from the README and the
lesson it serves and reaches students with `git pull`.

Open [the lab homepage](index.html) to try the development candidate. See the
[developer guide](LAB_GUIDE.md) and [current handoff](docs/HANDOFF.md).
