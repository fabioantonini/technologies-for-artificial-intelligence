---
title: "Introduction and the Machine Learning Workflow"
subtitle: "Lesson 1 — Technologies for Artificial Intelligence"
author: "Fabio Antonini — Università degli Studi dell'Aquila"
date: "Lesson 1 · academic year 2026/27 · reading time about 70 minutes"
---

## Lesson plan

| Time | Minutes | Segment | Material |
|---|---|---|---|
| 0:00–0:15 | 15 | Course introduction and assessment | Slides 1–8 |
| 0:15–0:25 | 10 | Environment check | `Course/Setup/` |
| 0:25–0:50 | 25 | What learning from data means | Slides 9–24 |
| 0:50–1:05 | 15 | A short history | Slides 25–34, `Resources/` |
| 1:05–1:15 | 10 | **Break** | — |
| 1:15–1:30 | 15 | The three kinds of learning | Slides 35–40 |
| 1:30–1:45 | 15 | **Notebook 01** — one dataset, three questions | Slide 41 |
| 1:45–1:50 | 5 | The workflow, the map | Slide 42 |
| 1:50–2:30 | 40 | **Notebook 02**, or atoms 1–4 — the workflow, live, with slides 44–57 | Slide 43 |
| 2:30–2:35 | 5 | How models mislead: the frame | Slide 58 |
| 2:35–2:55 | 20 | **Notebook 03** — four failures, live, with slides 60–69 | Slide 59 |
| 2:55–3:00 | 5 | Homework set, questions | Slides 70–71 |
| | **180** | **Total** | **71 slides, 3 notebooks** |

Slide 1 is the title slide, so the numbers above match the page numbers in
`Slides/introduction_and_workflow_slides.pdf`. Each notebook is announced by its
own slide and worked live alongside the slides that follow it, rather than
instead of them.

---

## 1. What this course is, and what it is not

This is a course about the **foundations** of machine learning: the methods, the
mathematics beneath them, and the experimental discipline needed to tell a result that
holds from one that merely looks good.

It is deliberately not a tour of current AI products. Large language models,
transformers and agent architectures are covered elsewhere in the programme. What you
learn here is what those systems are built on, and — more importantly — how to judge
whether any such system actually works.

You arrive with an advantage and a gap, and it is worth naming both.

**The advantage** is that you can already program. You will not spend this course
fighting Python, and you will be able to implement methods from scratch rather than
only calling them. That matters: a method you have built once is a method you
understand.

**The gap** is that programming ability lets you produce results faster than you can
judge them. Within a few weeks you will be able to write thirty lines that yield 95%
accuracy on something. The hard question — the one this course exists to answer — is
whether that number means anything at all. Lesson 5 is devoted to it, and Lesson 1
begins raising it.

---

## 2. What learning from data means

Start with the problem that machine learning solves, and notice that it is a problem
about *specification*, not about computation.

Suppose you must write a program that decides whether an email is spam. You could try
to write the rules by hand: flag messages containing certain words, or arriving from
certain domains. You would produce something that works for a week. Spam adapts; your
rules do not; the list of exceptions grows until nobody can maintain it.

![](spam_rules.png)

*The problem you cannot specify. Every rule catches some spam and some legitimate mail, and the list never converges.*

The difficulty is not that the program is hard to write. It is that **you cannot state
the rule**. You recognise spam instantly and cannot articulate how.

Machine learning inverts the approach. Rather than specifying the rule, you supply
examples and let a procedure search for a rule consistent with them.

![](rules_versus_learning.png)

*The inversion. Programming takes rules and data and produces answers; learning takes data and answers and produces the rules.*

### 2.1 The formalisation

**First, what a piece of data actually is**, because the symbols below are
easier to read once you have seen one.

Notebook 02 works on 569 breast tumours. Each is described by 30 numbers
computed from a digitised image of a tissue sample — the first four of them, for
the first tumour in the file, are a mean radius of 17.99, a mean texture of
10.38, a mean perimeter of 122.80 and a mean area of 1001.0, and 26 more follow.
That list of thirty numbers **is** one input, written $x_1$. What we want to
predict about it, `malignant`, is its label $y_1$; the dataset codes it as 0,
with `benign` as 1.

Stack all 569 of those rows and the table is the **design matrix** $X$, with
shape $569 \times 30$:

$$X = \begin{pmatrix}
17.99 & 10.38 & 122.80 & \cdots & \\
20.57 & 17.77 & 132.90 & \cdots & \\
\vdots & \vdots & \vdots & \ddots &
\end{pmatrix}
\qquad
y = \begin{pmatrix} 0 \\ 0 \\ \vdots \end{pmatrix}$$

**One row per example, one column per feature.** The course writes $m$ for the
number of examples and $n$ for the number of features, so here $m = 569$ and
$n = 30$. Those two letters mean that in every lesson of this course, and they
are never swapped; the full list of symbols is in *Notation used in this lesson*
at the end of this handout.

A **feature** is a column: one measured quantity, recorded for every example.
The thirty columns are not the tumour, they are what somebody decided to measure
of it — and deciding what to measure, and what to do with the columns you were
given, is the whole of lesson 2.

With that in hand the abstraction is short.

We have an input space $\mathcal{X}$ (emails, tumour measurements, images) and an
output space $\mathcal{Y}$ (spam or not, malignant or benign, a price). We assume
pairs $(x, y)$ are drawn from some fixed but unknown probability distribution
$\mathcal{D}$ over $\mathcal{X} \times \mathcal{Y}$.

![](learning_setup.png)

*The setup in one picture: an unknown distribution, a sample drawn from it, a model chosen using that sample, and the world it will actually meet.*

We want a function $f: \mathcal{X} \to \mathcal{Y}$ that predicts well. "Well" needs a
definition, so we introduce a **loss function** $L(\hat{y}, y)$ measuring the cost of
answering $\hat{y}$ when the truth is $y$. The quantity we actually care about is the
**expected risk**:

$$R(f) = \mathbb{E}_{(x,y) \sim \mathcal{D}} \left[ L(f(x), y) \right]$$

This is the average loss over all data the world might produce — including data that
does not exist yet. It is the thing we want to make small.

And it is **not computable**, because $\mathcal{D}$ is unknown. All we hold is a finite
sample $S = \{(x_1, y_1), \dots, (x_m, y_m)\}$, so we compute the **empirical risk**
instead:

$$\hat{R}_S(f) = \frac{1}{m} \sum_{i=1}^{m} L(f(x_i), y_i)$$

and choose, from a family $\mathcal{F}$ of candidate models, the one that makes it
smallest:

$$\hat{f} = \arg\min_{f \in \mathcal{F}} \hat{R}_S(f)$$

This is *empirical risk minimisation*, and
essentially every method in this course is an instance of it.

**What $L$ actually is.** So far it is a placeholder, and it should not stay one. The
simplest choice for a classifier is the **zero-one loss**: $L(\hat{y}, y) = 0$ when
$\hat{y} = y$, and $1$ otherwise. Under it the expected risk is the probability of
being wrong and the empirical risk is the error rate on the sample — so **accuracy is
$1 - \hat{R}_S(f)$**. Every accuracy the notebooks print is one minus an empirical risk.
(The other two scores of notebook 01, the adjusted Rand index and $R^2$, are not: each
has its own definition, in the notebook.) Notebook 02 reaches 0.986 on its 143 test examples: two mistakes, so
$\hat{R}_T(f) = 2/143 = 0.014$.

**And the choice is not cosmetic.** $L$ is where you state what counts as a bad
mistake, before any model exists. Zero-one loss says every error costs the same, which
is almost never true — a missed malignant tumour and a false alarm are not the same
event, and Section 6 draws the two costs side by side. Lesson 3 replaces zero-one with squared error
for continuous targets, Lesson 4 with cross-entropy, and Lesson 4 goes further and
gives the two kinds of mistake separate prices. Changing $L$ changes which $f$ wins,
which is why it is a modelling decision and not a technicality.

**What "choose the $f$ that makes it small" looks like.** Learning is a search: fix a
family of candidate models, measure each one's empirical risk on the training data,
keep the one with the smallest. The smallest family that makes the point has one
feature and one parameter — *call a tumour malignant if its mean radius exceeds $t$* —
so every value of $t$ is a candidate. Notebook 02 tries all 355 thresholds that fall
between neighbouring training values and keeps the one with the fewest mistakes on
the 426 training tumours: $t = 15.04$, training error 0.108, so training accuracy
— the share of answers that are right — 0.892. On the 143 test tumours it never saw,
0.888.

![](learning_search.png)

*Top, the training tumours along one feature, malignant above and benign below, and
the threshold the search kept. Bottom, the training error of every candidate
threshold: learning is walking along this curve and keeping its lowest point. The two
panels share their horizontal axis because the parameter is itself a radius value: on
top the axis holds each tumour's radius, the data; at the bottom it holds the candidate
threshold $t$, the parameter being chosen.*

**The same rule as a linear model.** "Malignant if mean radius $> t$" is "malignant if
$w_1 \cdot \text{radius} + b > 0$" with $w_1 = 1$ and $b = -t$. The coefficient is
fixed, so the one number being searched for is the intercept: $b = -15.04$. Fixing
$w_1 = 1$ loses nothing. Any positive $w_1$ gives the same rule — $w_1 = 2$ with
$b = -30.08$ still says "radius above 15.04" — so with a single feature only the ratio
$-b/w_1$ matters, and that ratio is the threshold.

The model that reaches 0.986 later in the notebook follows the same plan with all 30
features: a much richer family — weighted sums of the features — and a smarter search
than trying every candidate one by one, which is Lesson 3's subject. One thing does
change: the loss. The threshold search counted training mistakes; logistic regression
minimises a smooth loss on its probabilities, with a penalty on large coefficients, so
the weights it keeps are not necessarily the ones with the fewest training mistakes.
Lesson 4 says which loss, and why.
Here training and test accuracy are close, because a one-threshold family is too
small to memorise anything. A richer family is where that stops being true.

### 2.2 The gap that explains the whole course

Here is the crux. We minimise $\hat{R}_S(f)$ but care about $R(f)$, and the two are
not the same number.

![](risk_gap.png)

*The quantity we want and the quantity we can compute are not the same. Read the legend carefully: the curves are two different quantities, not one quantity measured on two datasets. The blue one is an average over the sample in hand; the red one is an average over the whole distribution, which no dataset gives you. Everything in this course is about keeping the gap between them small and honest.*

**Why the red curve can be discussed at all, if it cannot be computed.** Because
$R(f)$ is what we are actually buying — the model will meet the world, not the
training set — and because it can be *estimated without bias*. Empirical risk is
defined on any sample, not only the training one: measure it on rows the fitting
procedure never touched and, by the argument in Section 2.3, it is centred on
$R(f)$. There is no separate "expected risk on the training data" and no separate
one "on the test data"; there is one $R(f)$, a property of $f$ and $\mathcal{D}$,
and two samples that estimate it with very different honesty. The one curve in this
figure that is ever plotted from real data is the blue one; the red is drawn from
theory here, and measured in lesson 5's notebook 02, where the true function is
known by construction and $R(f)$ therefore computable.

A sufficiently flexible $f$ can drive the empirical risk to zero by memorising the
sample — storing every pair and reciting the answer. Its expected risk would be
terrible: it has learnt the sample rather than the pattern. That is **overfitting**,
and it is the central difficulty of the field.

![](overfitting.png)

*The same twenty-two points fitted three times. The dashed line is the pattern the data really came from, which no method gets to see. Left, a straight line is too rigid to follow it. Right, a degree-18 polynomial passes almost exactly through every sample point and shoots off the scale between them — its empirical risk is nearly zero and it has learnt the noise, not the pattern. The middle one is what we want, and nothing in the training error distinguishes it from the right-hand one.*

**Why the blue curve can only fall, and the condition hidden in "only".** The three
families in that figure are nested: a straight line is a degree-4 polynomial whose top
three coefficients are zero, and a degree-4 polynomial is a degree-18 one in the same
way. A larger family can always reproduce the best member of a smaller one, so its best
training error cannot be higher. On those twenty-two points (a synthetic sample: a
sine wave plus random noise, generated by `overfitting()` in `Figures/make_figures.py`) the training mean squared
error the best member reaches falls from **0.259** at degree 1 to **0.054** at
degree 4 and **0.014** at degree 18.

The argument is about the *best* member of each family, though, and it holds only if
the fitting procedure finds it. Ask `np.polyfit` for degree 21 — twenty-two coefficients
for twenty-two points, enough to pass through every one of them exactly — and it returns
a training error of **0.0152**, *higher* than the 0.0149 it returns at degree 20. The
powers $x^0$ to $x^{21}$ on $[0, 1]$ are so nearly parallel that the solver loses the
exact answer to rounding; lesson 3 measures this as the condition number. Write the same
family in a better-conditioned basis and degree 21 reaches zero, as it must. The fall is
a property of the families; what a solver delivers can fall short of it.

So the practical question is never "how well does the model do on the data I fitted
it to?" — that number is always optimistic and sometimes meaningless. It is "how well
will it do on data it has never seen?"

Since $R(f)$ cannot be computed, we estimate it: hold out part of the sample, never
let the fitting procedure touch it, and measure there. **That is the entire reason the
test set exists.**

### 2.3 Why holding data out actually works

**The picture first.** Imagine a revision session the week before an exam, in
which the lecturer works through exactly the exercises that will be on the
paper — not deliberately, simply because those are the exercises on their mind.
The class does very well. Nobody cheated, and every mark was earned. But the
marks now measure how well those particular exercises were rehearsed rather
than how well the subject is understood, and nothing in the marks themselves
tells the two apart.

A test set is that exam paper. It measures generalisation only for as long as
nothing has rehearsed on it — for as long as nothing about it influenced the
model. That is the entire content of the rule, and the argument below is that
sentence made precise.

The rule is easy to state and easy to treat as hygiene. It is worth seeing why it is
not — the justification is short, and it tells you exactly when the rule has been
broken.

The difficulty is not that a sample is small or unrepresentative. It is this:

> If the same data both **chooses** the model and **judges** it, the judgement is no
> longer an unbiased estimate. It is systematically optimistic.

An analogy that lands in a lecture: the exercises rehearsed in the revision session
cannot also be the exercises that are marked. Nobody cheated — the same questions
simply did two jobs at once, and the mark inherited the optimism.

Now the reason a held-out set repairs this. Suppose we fix a function $f$ using the
training data alone, and then evaluate it on a test set $T$ drawn from the same
distribution $\mathcal{D}$ and never consulted while choosing $f$.

Because $f$ was fixed before $T$ was drawn, each test example is just a fresh draw
from $\mathcal{D}$ as far as $f$ is concerned, so the loss it produces has expectation
$R(f)$ — that is the definition of $R$. The test score averages $m$ of those, and the
expectation of an average is the average of the expectations:

$$\mathbb{E}_{T \sim \mathcal{D}^{m}} \left[ \hat{R}_T(f) \right]
  = \frac{1}{m}\sum_{i=1}^{m} \mathbb{E}\left[L\left(f(x_i), y_i\right)\right]
  = \frac{1}{m} \cdot m \cdot R(f) = R(f)$$

**One step of that turns on when $f$ was fixed: the second equality.** The first holds
for any $f$, because the expectation of an average is always the average of the
expectations. The second replaces each $\mathbb{E}[L(f(x_i), y_i)]$ with $R(f)$, and that
needs $f$ not to depend on row $i$. Consult the test set while choosing $f$ and this is
the step that fails: $f$ was bent towards the very row it is now being scored on.

**In practice nobody draws a fresh test set.** We split one dataset in two. If its rows
are independent draws from $\mathcal{D}$ and the split is random, the held-out rows are
independent of the training rows and the argument applies as it stands. Stratifying fixes
the class counts of the test set in advance, so its rows are no longer exactly
independent draws; the effect is small and the argument still holds to a good
approximation. What no split can repair is a dataset that does not represent the cases
the model will meet: then every row, training and test, comes from the wrong
$\mathcal{D}$.

The empirical risk on the test set is an **unbiased estimator of the expected risk** —
the quantity we said was not computable. That equation is what the test set buys, and
it is worth writing on the board.

**Read the expectation carefully, because it is easy to over-read.** The subscript
$T \sim \mathcal{D}^{m}$ says the average is taken over *all* the test sets of size $m$
that could have been drawn from $\mathcal{D}$ — not over the single test set you
actually hold. Your test set is a draw from that collection, and it is still too
optimistic or too pessimistic by some amount. What the equation promises is only that
the amount is not *systematically* in one direction: repeat the whole experiment many
times with fresh test sets and the scores centre on $R(f)$.

So "unbiased" is a statement about the *procedure*, not a guarantee about *your
number*. It says the target is the right one; it says nothing about how far a single
shot lands from it. That second question — the spread rather than the centre — is what
Section 2.4 measures, and it is why a test score quoted without an error bar is
incomplete.

Notice precisely what the argument depends on: **the independence of $T$ from $f$**.
Not on the size of the split, not on the proportion, not on stratification —
holding each class in the same proportion in both halves. The moment
the test rows influence any decision — a mean used for scaling, a ranking used to
select features, a comparison used to pick a model — $f$ ceases to be independent of
$T$, the second equality above fails, and the estimate is no longer guaranteed to be unbiased.
When the decision used the test labels, as a feature ranking or a comparison of models
does, the estimate is optimistic on average. When it used only the test inputs, as a
scaler does, it can move either way or not at all. In both cases the amount is unknown,
and the score can no longer be trusted as an independent measurement.

That is why the rule is "nothing is learned from the data before the split", not
"remember to keep some data aside". Notebook 03 breaks exactly this independence and
obtains **77% accuracy on labels generated by a coin flip**.

![](selection_tail.png)

*How that happens, on the very data that produces the 77%. Every one of the 5000 columns has a true correlation of zero with the label; a sample correlation measured on 200 rows lands within about $1/\sqrt{m} = 0.07$ of zero, which is the shaded band. Look at where the triangles are: the twenty columns the selector kept are the extremes of that distribution, in both tails, with no signal in any of them. And those extremes were read off all 200 rows — including the 60 that were about to become the test set.*

**Why the selector lands there is worth stating, because it is not bad luck.**
`SelectKBest` is a ranking, not a test: it never asks "does this column carry signal?",
a question it could answer *no* to. It asks "which are the best $k$?", sorts all 5000
by strength of association and returns the top of the list. It cannot return nothing.
So when every true correlation is zero, sorting by strength is sorting by luck, and
"the top 20 out of 5000" is a description of the tail. Selecting the extremes is not
an accident of the method — it is exactly what the method was asked to do.

The size of those extremes follows from the same two numbers as everything else here.
The largest of $n$ draws with spread $\sigma$ sits near $\sigma\sqrt{2 \ln n}$, so with
$\sigma = 1/\sqrt{200} = 0.071$ and $n = 5000$ the biggest is predicted at
$0.071 \times 4.13 = 0.29$. Notebook 03 measures 0.27, and the twenty kept columns run
from 0.20 upwards — between **2.8 and 3.9 standard deviations from zero**. A
correlation of 0.27 on 200 rows would look like a finding in a paper. It is the maximum
of five thousand coin flips.

The test information did not enter through the rows. It entered through the choice of
columns, which is why nothing in the code looks wrong. And note what is *not* at fault:
notebook 03's corrected pipeline makes the identical `SelectKBest` call, placed where it
only ever sees training rows. The tool is fine; the line it was called on was
not.

### 2.4 How much to hold out, and how much to trust it

**The picture first.** A test score is a measurement, and measurements have
error bars. Ask a hundred people whether they will vote for a party and you
would not report the result to three decimal places; ask a thousand and the
figure steadies. A test set works the same way: the fewer examples it holds,
the noisier the number it gives you.

That is where the trade-off comes from. Move examples into the test set and the
measurement steadies but the model has less to learn from; move them the other
way and you get a better model whose quality you know less precisely.

Size is only half of it. Even at a fixed size, *which* rows land in the test set
is a draw of its own, and Section 7 measures how much that alone moves the score.

Two practical consequences follow, and both surprise people.

**The estimate has a variance of its own.** An accuracy measured on $m$ test examples
is a proportion — one minus the empirical risk under the zero-one loss of Section 2.1,
counted over $m$ independent draws — and its error bar follows from that description
in two steps.

Each test row is a yes/no outcome: the model is right, with probability $p$, or wrong.
A single such draw has variance $p(1-p)$, which is largest at $p = 0.5$ and shrinks to
nothing as $p$ approaches either end — a model that is right almost always is also
*consistently* right. Accuracy is the average of $m$ independent draws of that kind,
and averaging $m$ independent quantities divides the variance by $m$:

$$\operatorname{Var}(\text{accuracy}) = \frac{p(1-p)}{m}
  \qquad\Longrightarrow\qquad
  \mathrm{SE} = \sqrt{\frac{p(1-p)}{m}}$$

the standard error being the square root of the variance. (Lesson 5 returns to this
division by $m$ and asks what happens when the $m$ measurements are *not*
independent — the answer is a second term, and a much wider error bar.)

**Which $p$?** The formula needs the model's *true* accuracy, $p = P(f(X) = Y)$ — under
the zero-one loss that is $1 - R(f)$, and it is exactly as unknown as $R(f)$ itself.
What we hold is the *measured* accuracy, $\hat{p} = 141/143$; the hat marks an estimate,
as it does on $\hat{R}$. So the standard error is computed by putting $\hat{p}$ where
the formula wants $p$. The formula itself is exact; this substitution is the
approximation, harmless when there are plenty of errors to count and a reason for caution
here, where there are two.

In Notebook 02 the test set holds 143 examples and the accuracy comes out at 0.986.
That gives a standard error of about **one percentage point**, so reporting "0.986" to
three decimal places claims a precision we do not have: the third digit is noise. This
is the same observation that Section 7 makes about single splits, arriving from the
other direction.

**Turning the standard error into an interval has a limit worth meeting here.** The usual
recipe, $\hat{p} \pm 1.96\,\mathrm{SE}$, assumes that measured accuracies follow a
normal distribution, the symmetric bell curve. That is an approximation, and it needs
enough right and wrong answers to be trusted — the usual rule of thumb asks for at least
five of each. But 0.986 of 143 is **two errors**, and
$m\,p(1-p) \approx 2$. Push the approximation anyway and it returns an interval running
from **96.7%** up to **100.5%**: it admits accuracies above 100%, which settles the matter without any
further argument. A method that does not lean on the approximation puts the lower bound
at **95.0%** instead — 1.6 points below what the approximation promised, so the
approximation erred in the flattering direction. Lesson 5 takes up how such an interval is properly built. What
belongs here is the habit: ask whether a formula is admissible before quoting the number
it gives you.

**Hence the trade-off in choosing the split.** A larger test set gives a more stable
estimate — the standard error falls as $1/\sqrt{m}$. A larger training set gives a
better model. With thousands of examples, holding out 20-30% costs little and buys a
reliable number. With a few hundred, both sides hurt at once, which is precisely the
situation cross-validation is designed for. Lesson 5 takes it up.

**Two properties, two controls.** Sections 2.3 and 2.4 together say how to read the one
number a test set gives you. **Independence controls the bias**: a test set that nothing
was tuned on is not systematically optimistic. **Size controls the variance**: 143 rows
leave an error bar of about a point either way. Neither does the other's job — a huge
test set that was consulted while choosing the model is precisely wrong, and a pristine
one of ten rows is honestly useless. So 0.986 is not a property of the model. It is
the result of measuring that model on one particular independent sample, and the
sentence that reports it fairly is "on an independent test set of 143 examples we
measured 0.986, give or take about a point". What independence buys is honesty, not
certainty.

### 2.5 One simplification we are making today

This lesson speaks of a training set and a test set. In practice three roles are
needed:

| Set | Used for | How often you may look |
|---|---|---|
| **Training** | Fitting the model | Freely |
| **Validation** | Choosing between models and settings | Freely |
| **Test** | The final reported number | Once |

![](split_scheme.png)

*Train and test today; lesson 5 adds the validation set that every choice should actually be made on.*

Today we do not need the middle one, because no choice is made by looking at scores on
held-out data. Notebook 02 chooses its one-feature threshold among 355 candidates, but on
the training rows; the logistic regression is decided in advance and nothing in it is
tuned; the baseline is there to compare with, not to choose from. As soon as you compare ten candidates and report the best, you have
*selected* using whatever data you compared them on — and if that was the test set, the
winning number is optimistic again, for exactly the reason in Section 2.3. The
selection is a decision, and decisions are what the test set must stay independent of.

**"Once" is not a claim that the measurement is precise** — Section 2.4 has just shown it
is not. It is a claim about what looking does. Score model A on the test set, adjust
something, score B, adjust again, score C, and stop because C scored highest. No step
was dishonest, and yet C was chosen *by the test set*, which has quietly become a
validation set; the number reported for C inherits the optimism of Section 2.3. The
rule is not "look once because one look is enough". It is "every look that changes
something is a choice, and the test set must not make choices".

Everything in Lesson 5 elaborates these three sections.

---

## 3. When not to use machine learning

An unfashionable section, and the most immediately useful one.

**When the rule is known.** If you can state the rule, write it. Nobody should train a
classifier to detect whether a number is even. This sounds obvious and is violated
constantly, usually because ML is the interesting option.

**When you cannot obtain representative data.** A model learns the distribution it was
trained on. If your sample comes from a different population than the one you will
deploy on — different hospital, different season, different user base — the model's
measured performance says little about its real performance.

**When errors are catastrophic and nobody reviews them.** This one is easy to misread
as something you can only discover after deployment, so read it carefully: every
judgement it asks for can be made *before* a single line is written.

Three facts, and none of them requires the model to exist.

*Design as if the model will be wrong.* No test score can promise otherwise: a finite
test set cannot rule out mistakes on inputs it does not contain, even when it shows none.
And the best model in this lesson, a good one, gets 2 of its 143 test cases wrong. You
cannot know in advance *which* cases it will miss — if you could, you would fix them.

*Whether a wrong answer can be undone is a property of the application, not of the
model.* A misfiled support ticket is reopened; a wrongly rejected loan applicant may
never come back; an incorrect dose is not returned. You know which of those you are
building today.

*Whether a human sees the output before it takes effect is a property of the
deployment.* A model that ranks cases for a clinician to review is a different system
from one that acts on its own, even if the weights are identical.

Multiply the three together. If errors are to be expected, cannot be undone and go unseen,
then no accuracy figure rescues the design, because the question was never "how often
is it right" but "what happens the times it is not". That is a decision about the
system around the model, and it is cheapest to make before the model exists.

**On "unexplainable", a qualification.** Being unable to say *why* a particular
prediction came out as it did is partly a consequence of the model family you choose,
not a fixed property of machine learning. A short decision tree (Lesson 7) states its
reasoning as a handful of rules; a linear model (Lesson 3) attributes its answer to
each feature by an amount you can read off. If a human will have to justify a decision
to the person it affects, that requirement belongs in the framing step of Section 6,
where it constrains which families are admissible — not in a paragraph at the end,
after a network has already been trained.

**When the data encodes an injustice you would be automating.** If historical decisions
were biased, a model fitted to them reproduces the bias — with an appearance of
objectivity that makes it harder to contest. The model is not neutral because it is
mathematical; it is a compressed summary of the decisions in its training data.

**When a simple baseline is already sufficient.** Often a threshold on one variable
solves 90% of the problem, is understandable by everyone, and needs no maintenance.
Establishing baselines first (Section 6) is partly a way of discovering this before
building something complicated.

---

## 4. A short history, and what it teaches

The field's history is worth an hour not for the anecdotes, but because its pattern
repeats and you are living through another iteration of it.

![](ai_timeline.png)

*Seventy years in one picture. The pattern worth recognising is the rhythm: a genuine advance, claims well beyond the evidence, and a correction expensive enough to cost a generation of funding.*

**1943 — the first artificial neuron.** McCulloch and Pitts model a neuron as a
threshold unit: it fires when the weighted sum of its inputs exceeds a threshold. The
model is a claim that thought might be computation.

**1950 — Turing's imitation game.** Turing sidesteps "can machines think?" and replaces
it with a question that can be tested by observation — an early instance of the move
this course keeps making: replace an unanswerable question with a measurable proxy, and
stay aware of the gap between them.

**1956 — Dartmouth.** The term *artificial intelligence* is coined at a summer workshop
whose proposal suggests that significant progress could be made in two months by ten
people. The optimism is not incidental; it is the pattern.

**1957 — the perceptron.** Rosenblatt builds a learning machine: weights adjusted from
examples rather than set by hand. It is the direct ancestor of everything in Lessons 9
and 10. Press coverage promises machines that will walk, talk and be conscious.

**1969 — the first winter begins.** Minsky and Papert prove the perceptron cannot
represent XOR. The limitation is real but narrower than the reception suggests — it
applies to a single layer, and multi-layer networks were not yet trainable. One hidden
layer of two units is enough to represent XOR: one unit computes OR,
$h_1 = [x_1 + x_2 \ge 0.5]$, another computes AND, $h_2 = [x_1 + x_2 \ge 1.5]$, and the
output fires when the first is on and the second off, $y = [h_1 - h_2 \ge 0.5]$, where
$[\cdot]$ is 1 when the condition holds and 0 otherwise. Run the four inputs through it
and it returns 0, 1, 1, 0. What was missing in 1969 was not a network that *could* do
it but a way to *learn* such weights. Funding collapses for a decade.

**1986 — backpropagation popularised.** Rumelhart, Hinton and Williams give a practical
way to train multi-layer networks, removing the objection. Enthusiasm returns; a second
winter follows in the early 1990s when results again fall short of promises.

**1990s–2000s — statistics takes over.** Support vector machines, ensembles and
probabilistic methods dominate. The framing shifts from "simulating intelligence" to
"estimating functions from data" — a retreat in ambition and an advance in rigour. Most
of this course lives here.

**2012 — deep learning arrives.** AlexNet wins ImageNet by a wide margin. The ideas are
largely from the 1980s; what changed is data and compute. This is worth pausing on: the
breakthrough came from scale, not from a new principle.

**2017 onwards — scale.** The transformer architecture, then models trained on
internet-scale corpora. Capabilities that surprised most researchers, alongside claims
that would have been familiar to anyone reading press coverage of the perceptron.

**What the pattern teaches.** Each cycle featured genuine advances, followed by claims
outrunning evidence, followed by correction. The technical lesson is that progress has
come as much from data and computation as from new ideas. The professional lesson is
that the ability to distinguish a demonstrated result from an extrapolated promise is
a durable skill — and it is, again, the skill this course is built to teach.

`Resources/history_of_ai.md` covers this in more depth, with the primary sources.

---

## 5. The three kinds of learning

The standard taxonomy divides methods by **where the target comes from**. That is the
distinction that matters; the algorithms often overlap.

![](kinds_of_learning.png)

*One dataset, three questions. What changes is not the data but what you ask of it.*

**Notebook 01 runs all three on one table**, and it is the only place in this lesson
where they can be compared without anything else changing: 178 Italian wines, 13
chemical measurements each, from three different cultivars. Every result quoted in
this section comes from it. Compare the three *questions*, not the three numbers:
0.981, 0.897 and 0.816 are scores of three different kinds — an accuracy, an adjusted
Rand index and an $R^2$ — and cannot be ranked against each other.

### 5.1 Supervised learning

Each example carries an answer that **somebody recorded**: $(x_i, y_i)$ pairs, where
$y_i$ lives outside the measurements $x_i$, that is, it is not one of the input columns.
The answer does not have to be a judgement: it can itself be measured, like the price a
house was sold for or tomorrow's temperature. What matters is that it was recorded as the
answer, separately from the inputs. The model learns the mapping and can be
checked against ground truth.

When $\mathcal{Y}$ is a finite set of categories the task is **classification**; when
it is continuous, **regression**. Lessons 3, 4, 6 and 7 are all supervised.

The cost is the labels. In practice this — not algorithms, not compute — is what
limits most projects.

Notebook 01 predicts the cultivar of 178 wines from 13 chemical measurements and
reaches **0.981** accuracy. It is worth noticing what kind of thing the target is:
**the cultivar is not one of the measurements.** It is the grape variety, an answer
written down about each wine rather than read off an instrument — which is exactly what
makes this the clean case of supervision, and what Section 5.3 will contrast against.

### 5.2 Unsupervised learning

No targets. The data is $\{x_1, \dots, x_m\}$ and the goal is structure: groups
(clustering), a lower-dimensional description (dimensionality reduction), or unusual
points (anomaly detection). Lesson 8.

**What is missing is not a loss.** It is easy to read "no targets" as "nothing to
minimise", and that is wrong. k-means minimises the total squared distance from each
point to its nearest cluster centre — the **within-cluster sum of squares (WCSS)** —
which is an empirical risk in exactly the sense of Section 2.1, with the loss measured
against the model's own summary of the data rather than against a label. Lesson 8
computes it by hand on six customers and shows why the algorithm can only decrease it. Principal component
analysis (PCA), also Lesson 8, minimises reconstruction error the same way.

What is missing is **ground truth to check the answer against**. An algorithm will
always return groups, whether or not the data contains any. Whether they correspond to
anything you care about is a judgement you must make, and it cannot be delegated to a
metric. That is the difficulty — and it is a problem of validation, not of
optimisation.

Notebook 01 makes that concrete by cheating deliberately. It throws the cultivar
labels away, runs k-means, and then — only as a teaching check, never as something
available in a real unsupervised problem — compares the groups it found against the
labels it hid, with the **adjusted Rand index**: 1 is perfect agreement, 0 is what
random groups would score. It comes to **0.897**. That is a happy accident of this dataset,
where the chemical groups genuinely are separated in space, and the notebook says so:
do not expect it. In a real problem there is no such comparison to make, which is
exactly the point.

**The gap of Section 2.2 does not disappear along with the labels.** WCSS falls as the
number of clusters rises, and with one cluster per example it is exactly zero. That is
the same memorisation that drives a flexible model's empirical risk to zero, in
different clothes: nobody labelled anything, and it is still overfitting. Lesson 8
shows two honest ways to choose that number, the elbow and the silhouette.

### 5.3 Self-supervised learning

**An intuition only — the method belongs to a later course.** It is worth having now,
because it is how the large models everyone has heard of are trained.

Nobody labels anything. Instead **part of the input is treated as the answer**: hide
one piece of each example and train the model to recover it from the rest. The value
hidden is real — it is a genuine measurement — but nobody asked for it to be predicted;
it is used as a target only because it was already there, which is why the supervision
costs nothing.

Notebook 01 hides one measurement, `flavanoids`, and predicts it from the other
twelve: $R^2 = 0.816$, where $R^2$ — defined in the notebook and used again in Lesson
3 — is the fraction of the squared error of always guessing the mean that the model
removed. Set it beside Section 5.1: there the answer lived *outside* the measurements
and somebody had to record it; here the answer is *one of* the measurements.

![](self_supervision.png)

*Where the labels come from when nobody labelled anything: hide part of the input and ask the model to reconstruct it.*

The reconstruction task itself is of no interest — it is a *pretext*. The point is that
solving it forces the model to represent how the parts of an input relate, and that
what it learned can then be reused on a task you do care about. Notebook 01 stops
before that step: a linear regression learns nothing worth reusing, so the part that
gives the idea its point is not shown here. Lesson 10 measures a related idea,
transfer learning, on images.

Formally nothing new is happening. The target $y$ is taken from $x$ itself, so
everything in Section 2 applies unchanged — the same expected risk, the same empirical
risk, the same gap between them, the same reason for holding data out. What changes is
only that the labels are free.

This is how modern large models are trained, and it explains their scale: text and
images exist in enormous quantities, and this technique needs no annotation. We do not
pursue it further here, but you should recognise it.

---

## 6. The end-to-end workflow

The order of these steps is not a convention. Several of them are only valid in this
order.

![](ml_workflow.png)

*The cycle, and the order that matters most: the split comes before anything is fitted, not after.*

**1. Frame the problem.** What is predicted, from what, and what would make an error
harmful? Which mistake is worse? Answer before modelling — the answers determine which
metric is honest, and a metric chosen after seeing results is a metric chosen to
flatter them.

![](error_costs.png)

*Two of these four cells are failures, and they are not the same size: a false alarm costs a follow-up test, a missed case sends a patient home who should not go. Accuracy adds all four up as though they weighed the same, which is why the metric cannot be chosen until this question has been answered.*

**2. Obtain and inspect the data.** Size, types, missing values, class balance,
obvious errors. Look before transforming.

![](class_distribution.png)

*Look before you touch anything. The class balance decides which metrics will mean something later: 357 benign against 212 malignant, so answering "benign" every time is already right 62.7% of the time.*

**3. Split.** Hold out a test set **now**, before anything is learnt. Every subsequent
decision uses the training portion only. See Sections 2.2-2.3 for why this is the load-
bearing step.

**4. Baseline.** The simplest thing that could work: predict the majority class,
predict the mean, threshold a single variable. Without this, a score has no meaning —
you cannot tell 95% accuracy that is excellent from 95% that is worse than answering
"no" every time.

**5. Preprocess and model, inside a pipeline.** Scaling, encoding and imputation all
*learn* from data (a mean, a set of categories), so they must be fitted on training
data only. A pipeline enforces this structurally. Doing it by hand works until the day
it does not, and that day is silent.

![](pipeline_versus_manual.png)

*The same two steps in the two possible orders. Look at where "split" sits on the top row: after the scaling, so the mean subtracted from the training rows was computed with the test rows included. Only the bottom row survives cross-validation honestly, and nothing about the top row raises an error.*

**6. Evaluate with a metric that matches the cost of being wrong.** Accuracy weights
every error equally. Real problems rarely do.

**7. Diagnose.** Where does it fail, and is the failure systematic? Error analysis
tells you more than a decimal place of accuracy.

**8. Iterate — with discipline.** Each look at the test set to guide a decision spends
some of its independence. Keep a validation set for choices, and reserve the test set
for the end. Lesson 5 makes this precise.

---

## 7. How models mislead

A reported score is a summary, and a summary is something with information removed.
Before the four failure modes, it is worth seeing what Notebook 02's headline number
left out: 0.986 is four separate counts added together, and only two of the four are
successes.

![](confusion_matrix.png)

*What a single accuracy figure hides: four outcomes collapsed into one number. Lesson 4 takes this apart properly.*

Two of the four counts give the two numbers this lesson needs. Call malignant — the
class that matters — positive. **True positives** (TP) are malignant tumours the
model flagged, **false negatives** (FN) malignant tumours it called benign, **false
positives** (FP) benign tumours it flagged. Then

$$\text{recall} = \frac{TP}{TP + FN}, \qquad \text{precision} = \frac{TP}{TP + FP}$$

Same numerator, different denominator. Recall divides by the row of the matrix,
every tumour that really was malignant: *how many of them did we catch?* Precision
divides by the column, every tumour we flagged: *how many of our alerts were right?*
Here the model catches 52 of the 53 malignancies and raises 53 alerts of which 52
are right, so both come to $52/53 = 0.981$ — equal only because the one miss and the
one false alarm happen to balance.

**Where the labels come from.** The model never outputs a label. For each tumour it
outputs a probability that the tumour is malignant — `predict_proba` in
scikit-learn — and `predict` turns that into a label by comparing it with 0.5. Where
the probability comes from is lesson 4's subject; here it is enough that it exists.
The malignancy we missed is a tumour the model gave 0.11, so the comparison called
it benign; the false alarm is a benign tumour it gave 0.62.

So those four counts are not a property of the model alone. They are what the model
produces *once a threshold has been chosen*, and on this problem nobody chose it:
0.5 is the default. Move it and precision and recall part company. At 0.10 the
missed malignancy is caught, recall $53/53 = 1.000$, but eleven benign tumours join
the alerts and precision falls to $53/64 = 0.828$.

![](precision_recall_tradeoff.png)

*One dot per tumour, on two rows: the 53 malignant cases above, the 90 benign below. Left to right is the probability the model gave to "malignant", and the black line is the 0.5 default — everything to its right is called malignant, everything to its left benign.*

Most of that picture is the model being certain, and it is the part to ignore: 105
of the 143 tumours sit within 0.02 of one end or the other. That crowd is where
0.986 accuracy comes from, and it tells you nothing about the threshold, because
no threshold you would consider moves any of it.

The lesson is in the middle. Between 0.11 and 0.62 lies everything the model was
unsure about: **12 tumours, 1 malignant and 11 benign**. At the 0.5 default only
two of those twelve fall on the wrong side — the malignancy at 0.11, missed, and
the benign case at 0.62, a false alarm. That is the 1 and the 1 in the confusion
matrix above, and it is the whole of the model's error.

Now slide the line, and watch the band rather than the numbers. Move it **down to
0.10** and it passes below the entire band: the missed malignancy is caught, and
every one of the 11 uncertain benign tumours turns into a false alarm. Those 11
are not a figure quoted from a table — they are the dots you can count to the left
of the line. Move it **up to 0.90** instead and no false alarm survives, at the
price of 7 malignancies missed.

Nothing about the model changed between those two sentences. The same fitted
coefficients, the same probabilities, the same 143 tumours; only the line moved.
That is what it means to say the threshold is a decision rather than a
calculation — and deciding it requires knowing what a missed cancer costs against
what a needless biopsy costs, which is not a question the data can answer.

**The sweep is a demonstration, not a procedure.** It was drawn on the test tumours, and
no threshold was chosen from it. The threshold is part of the model's decision rule, so
picking the best one here would be a choice made by the test set, which Section 2.5
forbids, even though no coefficient moves. A real threshold is chosen on training or
validation data; lesson 4 returns to it.

Four failure modes, all producing numbers that survive casual review, all demonstrated
in notebook 03.

**Data leakage.** Information from the test set reaches the training procedure.
Selecting features on the full dataset, scaling before splitting, or including a column
recorded after the outcome. Leakage inflates scores without any error being visible in
the code: notebook 03 obtains 77% accuracy on data that is pure random noise.

![](leakage.png)

*Selecting features before splitting: the test rows have already influenced which features exist, so the score that follows is not a measurement of anything.*

**Why the honest bar is not at 0.500.** It reads $37/60 = 0.617$, and nothing is wrong
with it. The labels are coin flips, so the *true* accuracy of any model here is 0.5, but
a score on 60 test rows is one measurement with the standard error of Section 2.4:
$\sqrt{0.5 \cdot 0.5 / 60} = 0.065$. The honest score is $(0.617 - 0.500)/0.065 = 1.8$
standard errors above 0.5, which luck alone produces, or exceeds, about one time in
twenty. Repeat the experiment on new noise and the honest scores fall on both sides of
0.5; the leaked ones stay far above it, as the next figure shows. So 50% is the expected
score, not a ceiling on any single one, and what gives leakage away is a score that is
*systematically* above it.

How bad that gets is not fixed — it depends on the shape of the table. The next figure
turns the two available handles, the number of rows and the number of columns, and
measures the damage each one does.

![](leakage_sensitivity.png)

*Both panels report the accuracy the leaked pipeline claims, on labels that are coin flips — so the honest answer is the dashed line at 0.500, and every point above it is pure illusion. Each panel turns one handle and holds the other fixed at the value named in its axis label; the two meet at 200 examples and 5000 columns, where both read 0.799. Bars are 95% intervals over 100 repetitions, small enough that the slopes are real.*

**Read the left panel from right to left**, because that is the direction its title
describes: starting at 400 examples and halving repeatedly, the claimed accuracy climbs
0.731, 0.799, 0.874, 0.955. Every halving of the data buys roughly eight more points of
fiction. The right panel reads the ordinary way and is much flatter: doubling the
candidate columns from 5000 to 10000 moves it 0.799 to 0.813, about one and a half
points.

That asymmetry is not an accident of this dataset, and it follows from how each side
scales. A noise correlation measured on $m$ rows has spread $1/\sqrt{m}$, so halving
the examples multiplies it by 1.41. The largest of $n$ such draws grows only like
$\sqrt{2\ln n}$, so doubling the columns multiplies it by 1.04. More columns buy more
lottery tickets; fewer rows make every ticket pay better.

The uncomfortable consequence is the one to remember. Leakage is at its most severe
exactly where data is scarce — and scarce data is also where a suspiciously good score
is least likely to be questioned, because there was never enough of it to check
against anything else.

**Imbalanced classes.** When 1% of cases are positive, answering "negative" always
scores 99%. Accuracy measures the class you are not interested in.

![](imbalance_matrix.png)

*99% accurate and detecting nothing. On a rare-event problem, accuracy measures the majority class and little else.*

**Shortcut features.** A column that is a consequence of the label rather than a
predictor of it — a treatment code, a follow-up appointment. The model leans on it and
collapses in deployment, where the column does not exist yet. No metric detects this;
only knowing how the data was recorded does.

![](shortcut_timeline.png)

*A shortcut feature — something that predicts the label in this dataset for a reason that will not survive contact with new data. Everything to the right of the marked moment happens after a prediction is needed, so none of it can be an input.*

**Single-split noise.** One train/test split gives one draw from a distribution. On a
small dataset the spread across splits can exceed the difference between two competing
models. A result quoted with no indication of variability is incomplete.

![](split_variance.png)

*One split is one measurement. Repeat it with a different seed and the number moves — which is why lesson 5 is about measuring properly.*

Notebook 03 takes the first 200 of the 569 tumours and repeats the same procedure — split,
fit, score on the 60 held-out tumours — thirty times, changing nothing but the seed that
decides the split. The accuracy runs from **0.917 to 1.000** — a spread of **0.083**
around a mean of 0.963. Nothing in that picture is a difference between model families or
settings. Two things do change with the seed: which tumours are in the test set, and,
because the model is fitted again each time, the fitted coefficients. So this spread is
not the standard error of Section 2.4, which holds one fitted model fixed and imagines
new test sets; it contains that effect and the refitting together.

That spread is larger than most improvements reported between competing methods, which
is the uncomfortable part. Run the code once, as real life allows, and you may report
any value in that range while a reader who sees one number cannot tell which you drew.
This is not fraud; it is the default behaviour of anyone who runs an experiment once.

The repair is to stop taking one draw. Five-fold cross-validation on this data gives
**0.960 ± 0.030** — almost the same centre, now with the spread reported alongside it.
Lesson 5 makes that the centre of the course.

---

## 8. Limits and responsibility

Three things worth stating on day one, since they shape everything that follows.

**A model is a compressed summary of its training data, including its injustices.** If
past decisions discriminated, a model fitted to them will too — and it will do so with
the appearance of objectivity, which makes the discrimination harder to challenge than
if a person had made it.

**Correlation is what these methods find.** Nothing in empirical risk minimisation
distinguishes a cause from a coincidence that happens to predict well in this sample. A
model can be highly accurate and completely wrong about *why*, which is why it can fail
abruptly when conditions change.

**Accuracy is not the only property that matters.** Whether a decision can be
explained to the person affected, whether errors are recoverable, and who bears the
cost of being wrong are all engineering requirements, not afterthoughts. They belong
in the framing step, not in a paragraph at the end of a report.

---

## 9. What to do before the next lesson

1. Verify your environment: JupyterLab running, all three notebooks executing top to
   bottom.
2. Work through the notebooks in order — 01 for the three kinds of learning, 02 for
   the shape of the process, 03 for the failure modes.
3. Take the quiz in `Quizzes/`.
4. **Complete the homework** in `Exercises/01_first_workflow.md`. Nothing is
   handed in: the next lesson opens by discussing it.

---

### Notation used in this lesson

| Symbol | Meaning |
|---|---|
| $x$, $X$ | one input, the design matrix |
| $y$, $\hat{y}$ | true target, prediction |
| $f$ | the function the model computes |
| $S$, $T$ | the sample used for training, the test set |
| $m$, $n$ | number of examples, number of features |
| $L$ | the loss on a single example |
| $R$, $\hat{R}$ | the expected risk, the empirical risk |
| $\mathcal{D}$ | the unknown distribution the data is drawn from |
| $p$, $\hat{p}$ | the true accuracy, the accuracy measured on a test set (Section 2.4) |
| $\mathrm{SE}$ | the standard error of a measured accuracy |

These carry the same meanings in every lesson of the course. Where a later lesson
needs a symbol for something else, it says so in its own table.

## Further reading

| Resource | Type | Why read it |
|---|---|---|
| [scikit-learn: common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) | Official docs | The library's own account of leakage and how pipelines prevent it |
| Turing, *Computing Machinery and Intelligence* (1950) | Paper | The imitation game in Turing's words; shorter and sharper than its reputation |
| Wolpert & Macready, *No Free Lunch Theorems* (1997) | Paper | Why no single method is best on every problem — the formal statement behind Lesson 6 |
| Sculley et al., *Hidden Technical Debt in ML Systems* (2015) | Paper | What goes wrong once a model leaves the notebook |
| Géron, *Hands-On Machine Learning*, ch. 1–2 | Book | A complementary treatment of the workflow, with a different worked example |
| `Resources/history_of_ai.md` | Course material | The historical arc in more depth, with primary sources |
