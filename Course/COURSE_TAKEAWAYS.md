---
title: "What to Take Away"
subtitle: "Technologies for Artificial Intelligence — the course in one document"
author: "Fabio Antonini — Università degli Studi dell'Aquila"
date: "Academic year 2026/27 · not examinable as such · reading time about 40 minutes"
---

# What to take away

This document is the course folded into one place, for the end of it and for the
months after. It adds nothing new: every idea in it is treated properly in a
lesson's handout, and every number comes from a lesson's notebooks.

It has three parts. **The ideas that run through every lesson**, which matter more
than any single method. **Each lesson in a few lines**: what you should be able to
explain without notes, and the one finding worth remembering. And **questions you
may be asked at a job interview**, with short answers that point back to the
lessons.

The exam is not this document. At the exam one of the exercises set is drawn and
you talk through your own notebook. Reading this the week before helps you see
where your exercise sits in the course, which is half of defending it well.

Lessons 8 and 10 are marked **study material**: this year they may not be taught in
class, and their exercises are not set. Their handouts, notebooks and atoms are
complete and worth studying on your own.

---

## 1. The ideas that run through every lesson

**A test score is a measurement, not a fact.** Holding data out makes the score
unbiased; it does not make it precise. A different split gives a different number,
and lesson 5 showed the same model scoring anything from 0.885 to a perfect 1.000 on
200 legitimate splits of the same data. Report a spread beside every score.

**Nothing is learned before the split.** Any step that computes something from the
data — a mean for imputation, a scaler, an encoding, a feature selection — must be
fitted on the training rows only. Put it inside the `Pipeline` and the rule holds by
construction. Lesson 1's 77% accuracy on labels drawn by a coin flip came from
breaking it once.

**A number means nothing without its baseline.** Always fit the dumbest model first:
the majority class, the mean, logistic regression before a network. Lesson 4's
96.20% accuracy caught none of the 76 failures, because "always healthy" scores
exactly that.

**Choose the family to fit the structure of the problem.** Tuning the wrong family
does not rescue it. In lesson 6 a linear model sat at the baseline, 0.613, on data a
kernel separated at 0.947: no amount of tuning moves a straight line around a ring.

**Flexibility is a cost as well as a power.** More flexible models fit the training
data better and can generalise worse. Every lesson has a dial for this — polynomial
degree, the penalty, k, depth, the number of trees, the width of a layer — and
cross-validation is how you set it.

**The threshold is a decision, not a property of the model.** A classifier produces
a score; turning it into an action needs a threshold, and the right one depends on
what each kind of mistake costs.

**Check what a model tells you before you believe it.** Feature importances, a
silhouette score, a two-dimensional picture of the data: each can point confidently
at the wrong answer. Lesson 7's forest put 54% of its importance on twenty columns of
pure noise.

**An assumption that is true beats flexibility that is not.** A convolutional
network can express fewer functions than a dense one, and generalises far better on
images, because the functions it gives up were the wrong ones.

---

## 2. Each lesson in a few lines

### Lesson 1 — Introduction and the machine learning workflow

**You should be able to explain:** what learning from data means (a loss, the
expected risk you want, the empirical risk you can compute); supervised,
unsupervised and self-supervised learning; the workflow — frame, split, baseline,
model, evaluate, analyse the errors; the confusion matrix, precision and recall; why
a test set must stay untouched.

**Take home:** **77%** accuracy on coin-flip labels, from leakage alone. A model can
look excellent and be worthless, and nothing raises an error when it is.

### Lesson 2 — Data: exploration and preparation

**You should be able to explain:** exploring before transforming; why values are
missing (completely at random, at random, not at random) and what mean imputation
costs; two outlier rules and what neither tells you; standardisation and why
distance and gradient descent need it; one-hot, ordinal and target encoding;
`ColumnTransformer` inside a `Pipeline`.

**Take home:** **94 of 128** imputed rows borrowed a value from the test set when the
imputer was fitted on every row. Preprocessing is part of the model.

### Lesson 3 — Regression

**You should be able to explain:** the linear model and the mean squared error
(MSE); the normal equation as a projection; gradient descent, the learning rate and
the condition number; polynomial features and overfitting; Ridge and Lasso, and why
the penalty needs scaled features; when a coefficient can be trusted.

**Take home:** **365** — `Ridge(alpha=0.01)` reduces the largest coefficient from
about 3.1 billion to 365. Charging for size buys stable coefficients and better
generalisation.

### Lesson 4 — Classification and evaluation metrics

**You should be able to explain:** logistic regression as a linear model of the
log-odds; cross-entropy as what maximum likelihood gives; the confusion matrix,
precision, recall and F1; the threshold chosen from the costs of the two errors; the
receiver operating characteristic (ROC) curve, the area under it (AUC) and the
precision-recall curve; class weights.

**Take home:** **96.20%** accuracy from a model that finds none of the 76 failures.
On imbalanced data, read accuracy against the majority-class baseline.

### Lesson 5 — Experimental methodology and model selection

**You should be able to explain:** a test score as a measurement with an error bar;
cross-validation and what it estimates; stratified and grouped folds; bias,
variance and noise; learning curves and what they prescribe; leakage that survives
cross-validation; `GridSearchCV` and why its best score is optimistic; nested
cross-validation.

**Take home:** **0.885 to 1.000** — 200 legitimate splits of the same data, one of
them reporting a perfect classifier. One split is one draw from a lottery.

### Lesson 6 — k-NN, Naive Bayes and support vector machines

**You should be able to explain:** k-nearest neighbours (k-NN) and the choice of k; the
curse of dimensionality; Naive Bayes and its independence assumption; the support
vector machine (SVM), the margin, slack and the parameter C; the kernel trick and
the radial basis function (RBF) kernel; how to choose between the families.

**Take home:** **0.613 to 0.947** — a linear model stuck exactly at the baseline where
a kernel comes within about a point of the noise ceiling. Choosing the family beats tuning the wrong one.

### Lesson 7 — Trees and ensembles

**You should be able to explain:** how a tree splits on Gini impurity; depth as the
bias-variance dial, and a budget of leaves; why one tree is unstable; bagging, the
out-of-bag score and random forests; feature importance and why to check it by
permutation; gradient boosting as trees fitted to residuals.

**Take home:** **54%** of a random forest's importance landed on 20 columns of pure
noise. An importance ranking is a claim to verify, not a fact to quote.

### Lesson 8 — Unsupervised learning *(study material)*

**You should be able to explain:** k-means and its two moves; choosing k with the
elbow and the silhouette; hierarchical clustering and DBSCAN, and the shapes each
can find; principal component analysis (PCA) as the directions of widest spread;
anomaly detection by reconstruction error.

**Take home:** **37 of 40** disguised accounts caught by reconstruction error,
invisible on any two-dimensional picture of all eight columns. Without labels,
every grouping is a claim to check.

### Lesson 9 — Neural networks

**You should be able to explain:** one neuron as one line; what a hidden layer adds,
and why the activation is needed; how a network learns — forward pass, loss,
backpropagation, the gradient step, mini-batches and epochs; softmax for many
classes; overfitting, early stopping and dropout; the vanishing gradient and why
the rectified linear unit (ReLU) helps.

**Take home:** **39 against 2.8** — what one hidden layer is worth on the sensor
acceptance test and on the handwritten digits. A great deal when inputs act
together, little when a weighted sum of them already does the work. Fit the linear
model first.

### Lesson 10 — Convolutional networks *(study material)*

**You should be able to explain:** convolution as one detector applied at every
position; output size, padding and stride; pooling; why a convolutional layer has
far fewer parameters; augmentation; transfer learning and when it helps.

**Take home:** **0.857 to 0.462** — a dense network's accuracy when the defect it
learned in the top band of the die moves to the bottom half; a convolutional one goes
0.980 to 0.985. The representation does most of the work.

---

## 3. Questions you may be asked at a job interview

Short answers, each pointing to the lesson that treats the question properly.
Practise answering aloud before reading the answer.

### Foundations

**Why do we need a test set, and why can we use it only once?**
Because the training error measures how well the model fits data it has seen, not
how it will do on new data. A test set gives an unbiased estimate only while nothing
about the model was chosen by looking at it; use it to decide, and it becomes part
of training. *(Lesson 1)*

**What is data leakage? Give an example.**
Information from outside the training data reaching the model during training, so
the evaluation is better than reality. Example: scaling or selecting features on
the whole dataset before splitting. The fix is a pipeline fitted on the training
rows only. *(Lessons 1, 2, 5)*

**What is the difference between a parameter and a hyperparameter?**
A parameter is learned from the data by fitting (a coefficient, a weight). A
hyperparameter is chosen around the fit (the penalty, k, the depth, the learning
rate), on validation data or by cross-validation, never on the test set.
*(Lessons 2, 5)*

**What is overfitting, and how do you detect it?**
Fitting the noise of the training sample: training error low, validation error much
higher. Detect it by comparing the two, or with learning curves; reduce it with
more data, regularisation or a simpler model. *(Lessons 3, 5)*

**Explain the bias-variance trade-off.**
Expected squared error splits into bias² (systematic error of the model family),
variance (sensitivity to the particular training sample) and irreducible noise.
More flexible models lower bias and raise variance. *(Lesson 5)*

### Data

**How do you handle missing values?**
First ask why they are missing: completely at random, at random given other columns,
or not at random. Then choose: drop, impute inside the pipeline, and often add a
missingness indicator, because the fact that a value is missing can carry
information. *(Lesson 2)*

**Why scale features, and which models need it?**
Distance-based methods (k-NN, SVM with an RBF kernel) and anything trained by
gradient descent or penalised (Ridge, Lasso, neural networks) are sensitive to
units. Trees are not. *(Lessons 2, 3, 6)*

**One-hot, ordinal or target encoding: when each?**
One-hot when categories have no order and are few; ordinal only when the order is
real; target encoding for many categories, but it leaks unless it is cross-fitted
inside the pipeline. *(Lesson 2)*

### Models

**Ridge or Lasso?**
Both charge for large coefficients. Ridge shrinks them all and keeps every feature;
Lasso can set some exactly to zero, so it also selects. With correlated features
Ridge spreads the weight, Lasso tends to pick one. *(Lesson 3)*

**Why does logistic regression use cross-entropy rather than squared error?**
Cross-entropy is what maximum likelihood gives for a yes/no outcome, it is convex in
the weights, and its gradient does not vanish when the model is confidently wrong.
Squared error through a sigmoid has neither property. *(Lesson 4)*

**What does the C parameter of an SVM do?**
It prices violations of the margin. A large C tolerates few violations (a narrower
margin, more risk of overfitting); a small C accepts more, for a wider margin. It
runs opposite to a regularisation strength. *(Lesson 6)*

**What is the kernel trick?**
A way to fit a linear boundary in a higher-dimensional space without computing the
coordinates there, because the algorithm needs only inner products, and a kernel
function gives them directly. *(Lesson 6)*

**What is the curse of dimensionality?**
In many dimensions all points tend to be nearly equally far apart, so "nearest" stops
meaning anything; irrelevant features make it worse. Distance-based methods suffer
first. *(Lesson 6)*

**Bagging versus boosting?**
Bagging fits many trees independently on resamples and averages them, to cut
variance. Boosting fits trees in sequence, each correcting the errors of the ones
before, to cut bias. A random forest is bagging with a random subset of features at
each split. *(Lesson 7)*

**How would you check a model's feature importances?**
Do not trust impurity-based importance alone: it favours features with many split
points, noise included. Use permutation importance on held-out data. *(Lesson 7)*

**How do you choose k in k-means?**
There is no label to check against. Look at the elbow of the within-cluster sum of
squares and at the silhouette, and above all at whether the groups are useful; check
that the result is stable across starts. *(Lesson 8)*

**What does PCA do?**
It finds the orthogonal directions of greatest variance, the eigenvectors of the
covariance matrix, and projects the data onto the first few. Standardise first, or
the column with the biggest units dominates. *(Lesson 8)*

### Evaluation

**Your model has 99% accuracy. Is it good?**
Compare with the baseline first: if 99% of cases belong to one class, predicting that
class scores 99% and finds nothing. Look at the confusion matrix, precision and
recall of the rare class. *(Lesson 4)*

**Precision or recall?**
Precision is about the alarms (how many are right), recall about the cases (how many
are found). Which matters depends on the cost of each error: a missed failure versus
a false alarm. *(Lesson 4)*

**What does the AUC measure, and what does it hide?**
The probability that a random positive is ranked above a random negative. It ignores
the threshold and calibration, and on imbalanced data it can look good while
precision is poor: report the precision-recall curve beside it. *(Lesson 4)*

**How do you choose a classification threshold?**
From the costs of the two errors, on validation data, never on the test set. With
calibrated probabilities the cost-optimal threshold is the cost of a false alarm over
the sum of the two costs. *(Lessons 4, 5)*

**Why cross-validate, and what does the spread across folds tell you?**
One split is one draw. Cross-validation averages several and shows how much the score
moves: two models whose scores differ by less than that spread have not been told
apart. *(Lesson 5)*

**What is nested cross-validation for?**
To estimate the performance of the whole procedure, tuning included. The best score
of a grid search is optimistic, because it was selected as the best. *(Lesson 5)*

### Neural networks

**Why do neural networks need non-linear activations?**
Without them any number of layers collapses into one linear function. The
non-linearity is what lets hidden units build new features. *(Lesson 9)*

**Explain backpropagation in two sentences.**
The chain rule applied backwards through the network: each weight's gradient is the
blame arriving at its unit times the input that weight received. One backward pass
gives every gradient at the cost of about one forward pass. *(Lesson 9)*

**What is the vanishing gradient problem?**
Backpropagation multiplies by each layer's activation slope; the sigmoid's slope is
at most a quarter, so through many layers the gradient reaching the first ones
becomes tiny and they barely learn. The ReLU, whose slope is one where active,
removes that cause. *(Lesson 9)*

**When is a neural network not worth it?**
When a linear model already does the work, the data are small and tabular, or the
model must be explained. Fit the simple model first and measure what the network
adds. *(Lesson 9)*

**Why do convolutional networks work on images?**
They assume what is true of images: a pattern means the same thing wherever it
appears (weight sharing) and nearby pixels belong together (locality). That
assumption removes most parameters and generalises from fewer examples.
*(Lesson 10)*

**What is transfer learning, and when can it hurt?**
Starting from weights trained on another task. It helps when your data are few and
the borrowed features fit them; frozen features that do not fit can make it worse
than training from scratch. *(Lesson 10)*

---

## 4. Where to go next

- `Course/BRIDGE.md` — what this course leaves you holding for the next one.
- `Course/MATHEMATICAL_TOOLKIT.md` — every mathematical tool the lessons use, each with
  a worked example and a pointer to where it is used.
- `Course/BIBLIOGRAPHY.md` — the books that explain the same material in another
  voice.
- Each lesson's `Docs/` — the handout for the derivations, the concepts index for the
  vocabulary, the commentary for the questions each slide raises.
- Each lesson's `Notebooks/atoms.ipynb` — small predict-then-run exercises, the
  quickest way to check that you can still do what the lesson did.
