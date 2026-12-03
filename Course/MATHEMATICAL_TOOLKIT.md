---
title: "The Mathematical Toolkit"
subtitle: "Technologies for Artificial Intelligence — every tool the lessons use, in one place"
author: "Fabio Antonini — Università degli Studi dell'Aquila"
date: "Academic year 2026/27 · a reference, not examinable as such · reading time about 60 minutes"
---

# How to use this appendix

The lessons use a small set of mathematical tools again and again. Each handout
introduces the ones it needs, at the moment it needs them; this appendix gathers them,
so that when a derivation in lesson 7 leans on something lesson 3 assumed, you can
check it in one place.

It covers the course, not mathematics: only what the ten handouts actually use. Each
entry gives the idea in words first, then the formula, then a small example with every
step shown, then the mistake most people make with it, and last **where it is used**,
as lesson and handout section: "L3 §3.1" is section 3.1 of lesson 3's handout. Lessons 8
and 10 are study material this year; their pointers are included all the same.

Every number in the examples is recomputed from its inputs by
`Course/toolkit_examples.py`, which also checks that each section pointer exists.

Notation follows the course table: $x$ an input, $X$ the design matrix, $y$ the target,
$\hat{y}$ a prediction, $w$ and $b$ coefficients and intercept, $m$ examples, $n$
features, $\alpha$ the learning rate and nothing else, $\lambda$ a regularisation
strength, $J$ a cost, $L$ the loss on one example.

---

# 1. Linear algebra

## 1.1 Vectors, the dot product and the norm

**The idea.** A row of data is a vector: one number per feature. The dot product
measures how much two vectors point the same way; the norm measures how long one is.

**The formulas.**

$$u \cdot v = \sum_{j=1}^{n} u_j v_j, \qquad \lVert u\rVert_2 = \sqrt{u \cdot u}, \qquad \lVert u\rVert_1 = \sum_j |u_j|$$

and $u \cdot v = \lVert u\rVert_2 \lVert v\rVert_2 \cos\theta$, with $\theta$ the angle between them.

**Worked.** $u = (3, 4)$, $v = (2, 1)$.

| quantity | formula | substitution | value |
|---|---|---|---|
| $u \cdot v$ | $u_1 v_1 + u_2 v_2$ | $3 \cdot 2 + 4 \cdot 1$ | 10 |
| $\lVert u\rVert_2$ | $\sqrt{u_1^2 + u_2^2}$ | $\sqrt{9 + 16}$ | 5 |
| $\lVert u\rVert_1$ | $\lvert u_1\rvert + \lvert u_2\rvert$ | $3 + 4$ | 7 |
| $\cos\theta$ | $u \cdot v / (\lVert u\rVert_2 \lVert v\rVert_2)$ | $10 / (5 \cdot \sqrt{5})$ | 0.894 |

A cosine near 1 means the two vectors point almost the same way.

**The slip.** Reading a large dot product as "similar". It also grows with the lengths:
two long vectors at a wide angle can beat two short ones that are parallel. The cosine
removes the lengths.

**Where used:** the linear model as $w \cdot x + b$, L3 §2.1; the kernel trick, which
needs only dot products, L6 §5.4; the weighted sum inside every unit, L9 §2.1.

## 1.2 Distances

**The idea.** How far apart two rows are, feature by feature. The Euclidean distance is
the straight line; the Manhattan distance walks along the axes.

**The formulas.** $d_2(p, q) = \lVert p - q\rVert_2$ and $d_1(p, q) = \lVert p - q\rVert_1$.

**Worked.** $p = (1, 2)$, $q = (4, 6)$, so $p - q = (-3, -4)$:
$d_2 = \sqrt{9 + 16} = 5$ and $d_1 = 3 + 4 = 7$.

**The slip.** Measuring distance on unscaled features. A column in thousands swamps a
column in units, and "nearest" then means "nearest in that one column". Standardise
first.

**Where used:** k-nearest neighbours, L6 §2.1; why scaling matters, L2 §5; the curse of
dimensionality, L6 §3.2; k-means, L8 §2.1.

## 1.3 Matrices and the design matrix

**The idea.** Stack the $m$ rows of data and you have a matrix $X$ with $m$ rows and $n$
columns. Multiplying it by a coefficient vector computes every prediction at once.

**The formula.** $\hat{y} = X\theta$, where $(X\theta)_i = \sum_j X_{ij}\theta_j$. In
lesson 3, $X$ carries a first column of ones so that $\theta_0$ is the intercept.

**Worked.** $X$ has rows $(1, 1)$, $(1, 2)$, $(1, 3)$ and $\theta = (0.667, 0.5)$: the
three predictions are $0.667 + 0.5 \cdot 1$, $0.667 + 0.5 \cdot 2$ and $0.667 + 0.5 \cdot 3$
(section 1.5 finds this $\theta$).

**The slip.** Getting the shape backwards. scikit-learn always wants $X$ as (examples,
features), even with one feature: a single column, not a flat list.

**Where used:** the design matrix, L1 §2.1 and L3 §3.1; standardised columns, L2 §5.1.

## 1.4 The inverse, and when it does not exist

**The idea.** The inverse $A^{-1}$ undoes $A$, as dividing undoes multiplying. A square
matrix has one only if its determinant is not zero, which means no column is a
combination of the others.

**The formula.** For a 2 × 2 matrix,

$$\begin{pmatrix} a & b \\ c & d \end{pmatrix}^{-1} = \frac{1}{ad - bc}\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}$$

**Worked.** $A$ with rows $(2, 1)$ and $(1, 1)$: determinant $2 \cdot 1 - 1 \cdot 1 = 1$,
so $A^{-1}$ has rows $(1, -1)$ and $(-1, 2)$. Check: $A A^{-1}$ is the identity.

**The slip.** "No error, so the inverse is fine". A matrix can be invertible and still
nearly singular: the answer is then dominated by rounding and noise. Section 1.7
measures how near.

**Where used:** the normal equation, L3 §3.1; redundant one-hot columns and the dummy
variable trap, L2 §6.1; collinear columns, L3 §7.3.

## 1.5 Least squares as a projection

**The idea.** The fitted values $X\theta$ can only lie in the space the columns of $X$
reach. Least squares picks the point of that space closest to $y$: its shadow. The
residual is what is left, and it is perpendicular to every column, because anything
else would mean the model could still use part of the error.

**The formula.** Perpendicular residual, $X^\top(y - X\theta) = 0$, gives the normal
equation

$$\theta = (X^\top X)^{-1} X^\top y$$

**Worked.** Three points, $x = (1, 2, 3)$ and $y = (1, 2, 2)$, with the column of ones.

| step | formula | value |
|---|---|---|
| $X^\top X$ | rows $(m, \sum x)$, $(\sum x, \sum x^2)$ | rows $(3, 6)$, $(6, 14)$ |
| $X^\top y$ | $(\sum y, \sum xy)$ | $(5, 11)$ |
| determinant | $3 \cdot 14 - 6 \cdot 6$ | 6 |
| intercept | $(14 \cdot 5 - 6 \cdot 11)/6 = 4/6$ | 0.667 |
| slope | $(-6 \cdot 5 + 3 \cdot 11)/6 = 3/6$ | 0.5 |

The residuals are $1 - 1.167$, $2 - 1.667$, $2 - 2.167$, that is $-0.167$, $0.333$,
$-0.167$. Their sum is 0 (perpendicular to the column of ones) and
$1 \cdot (-0.167) + 2 \cdot 0.333 + 3 \cdot (-0.167) = 0$ (perpendicular to $x$).

**The slip.** Thinking the residuals should be small one by one. They only have to be
perpendicular to the columns; individually they are as large as the noise.

**Where used:** L3 §3.1 and the worked example in L3 §3.2; the reconstruction in PCA,
L8 §5.2.

## 1.6 Eigenvalues and eigenvectors

**The idea.** For a symmetric matrix there are special directions that the matrix only
stretches, without turning. The stretch along each is its eigenvalue. A covariance
matrix's eigenvectors are the directions in which the data spread, and the eigenvalues
are how much.

**The formula.** $A v = \lambda_v v$. (The course keeps plain $\lambda$ for the
regularisation strength; here it is an eigenvalue.)

**Worked.** Two standardised columns with correlation $r = 0.8$ have covariance matrix
with rows $(1, 0.8)$ and $(0.8, 1)$. Its eigenvectors are the diagonals $(1, 1)/\sqrt{2}$
and $(1, -1)/\sqrt{2}$, with eigenvalues $1 + r = 1.8$ and $1 - r = 0.2$. Almost all the
spread lies along the first diagonal.

**The slip.** Running PCA on unscaled columns: the column with the largest units takes
the first component whatever its meaning.

**Where used:** curvature of the cost, L3 §4.3; PCA, L8 §4.2 and L8 §4.3.

## 1.7 The condition number

**The idea.** How stretched the cost's valley is. One learning rate serves every
direction, so the steep direction limits the step and the shallow one crawls.

**The formula.** $\kappa = \lambda_{\max} / \lambda_{\min}$, the ratio of the largest to
the smallest eigenvalue of the curvature matrix.

**Worked.** With the eigenvalues of section 1.6, $\kappa = 1.8 / 0.2 = 9$: the valley is
nine times steeper one way than the other.

**The slip.** Blaming gradient descent for being slow when the features are on wildly
different scales. Standardising shrinks $\kappa$; a smaller learning rate does not.

**Where used:** L3 §4.4; why scaling matters for gradient descent, L2 §5.2.

---

# 2. Calculus and optimisation

## 2.1 The derivative, and one step of gradient descent

**The idea.** The derivative is the slope: how fast a function rises at a point. To go
down, step against the slope. The step size is the learning rate $\alpha$.

**The formula.** $w \leftarrow w - \alpha\, f'(w)$. Near a minimum of curvature $c$ each
step multiplies the distance to the minimum by $1 - \alpha c$.

**Worked.** $f(w) = (w - 3)^2$, so $f'(w) = 2(w - 3)$ and $c = 2$. From $w = 5$ with
$\alpha = 0.25$:

| step | $f'(w) = 2(w - 3)$ | $w - \alpha f'(w)$ |
|---|---|---|
| 1 | $2(5 - 3) = 4$ | $5 - 0.25 \cdot 4 = 4$ |
| 2 | $2(4 - 3) = 2$ | $4 - 0.25 \cdot 2 = 3.5$ |

The distance to the minimum goes 2, 1, 0.5: it halves each step, and
$1 - \alpha c = 1 - 0.25 \cdot 2 = 0.5$ says exactly that.

**The slip.** Thinking a bigger $\alpha$ is always faster. Once $1 - \alpha c$ passes $-1$,
that is $\alpha > 2/c$, every step overshoots further and the method diverges.

**Where used:** L3 §4.1 to L3 §4.3; the learning rate in networks, L9 §6.1.

## 2.2 Partial derivatives and the gradient

**The idea.** With several parameters, each has its own slope with the others held
still. The gradient collects them into a vector that points uphill.

**The formula.** $\nabla J = (\partial J/\partial w_1, \dots, \partial J/\partial w_n)$, and the
update is $w \leftarrow w - \alpha \nabla J$.

**Worked.** $J(w_1, w_2) = w_1^2 + 3 w_2^2$ at $(1, 1)$: $\partial J/\partial w_1 = 2 w_1 = 2$
and $\partial J/\partial w_2 = 6 w_2 = 6$, so $\nabla J = (2, 6)$: the second direction is
three times steeper.

**The slip.** Treating the gradient as the direction to the minimum. It is the direction
of steepest descent *here*; in a stretched valley it points mostly across, not along.

**Where used:** linear regression, L3 §4.1; logistic regression, L4 §3.4; boosting's
residuals as a negative gradient, L7 §8; networks, L9 §4.3.

## 2.3 The chain rule

**The idea.** When a quantity depends on another that depends on a third, the slopes
multiply. Backpropagation is the chain rule applied from the loss back to every
weight.

**The formula.** If $L$ depends on $z$ and $z$ on $w$, then
$\partial L/\partial w = (\partial L/\partial z)(\partial z/\partial w)$.

**Worked.** One sigmoid unit with cross-entropy loss: $z = wx + b$, $\hat{y} = \sigma(z)$,
and then $\partial L/\partial z = \hat{y} - y$. With $x = 2$, $w = 0.5$, $b = -1$, $y = 1$:

| step | formula | value |
|---|---|---|
| $z$ | $0.5 \cdot 2 + (-1)$ | 0 |
| $\hat{y}$ | $\sigma(0)$ | 0.5 |
| $\partial L/\partial z$ | $\hat{y} - y = 0.5 - 1$ | -0.5 |
| $\partial L/\partial w$ | $(\partial L/\partial z) \cdot x = -0.5 \cdot 2$ | -1 |

The gradient is negative, so the step raises $w$, which raises $\hat{y}$ towards 1.

**The slip.** Forgetting a factor in a long chain. Every layer contributes its slope;
lose one and the gradient is wrong with no warning, which is why frameworks compute it
for you.

**Where used:** the gradient of cross-entropy, L4 §3.4; backpropagation, L9 §4.3 and
L9 §4.4.

## 2.4 Convexity

**The idea.** A convex function is a single bowl: every local minimum is the global one,
so gradient descent cannot get stuck in the wrong valley.

**The formula.** The function at a midpoint lies below the average of its values at the
ends: $f\big(\tfrac{a + b}{2}\big) \le \tfrac{f(a) + f(b)}{2}$.

**Worked.** $f(x) = x^2$, ends 1 and 3: $f(2) = 4$ and $(f(1) + f(3))/2 = (1 + 9)/2 = 5$,
and $4 \le 5$.

**The slip.** Expecting the same of a neural network. Its cost has many valleys, so the
starting point matters and two runs can end in different places.

**Where used:** least squares, L3 §3.1; cross-entropy against squared error through a
sigmoid, L4 §4.3; networks, L9 §3.4.

## 2.5 Products of small numbers: the vanishing gradient

**The idea.** Backpropagation multiplies one slope per layer. If every factor is below
one, the product shrinks geometrically with depth.

**The formula.** The sigmoid's slope is $\sigma(z)(1 - \sigma(z)) \le 1/4$, so through $k$
sigmoid layers the slopes alone give at most $(1/4)^k$.

**Worked.** Six layers: $0.25^6 = 0.000244$, one part in 4096.

**The slip.** Reading this as a bound on the whole gradient. The weights multiply in too;
the slopes alone set this factor.

**Where used:** L9 §6.4.

## 2.6 Constrained optimisation and Lagrange multipliers

**The idea.** To minimise a function along a constraint, look for the point where moving
along the constraint no longer lowers it: there the gradients of the function and of
the constraint are parallel. The multiplier is the ratio between them.

**The formula.** Minimise $f$ subject to $g = 0$: solve $\nabla f = \mu\,\nabla g$ together
with $g = 0$.

**Worked.** Minimise $x^2 + y^2$ subject to $x + y = 2$. $\nabla f = (2x, 2y)$ and
$\nabla g = (1, 1)$, so $2x = \mu$ and $2y = \mu$, hence $x = y$; the constraint gives
$x = y = 1$, $\mu = 2x = 2$, and the minimum value is $1 + 1 = 2$.

**The slip.** Thinking the multipliers are decoration. In the SVM they are the weights
$a_i$ of the training points, and the points with $a_i > 0$ are the support vectors.

**Where used:** the SVM's optimisation and its weights, L6 §5.2 and L6 §5.4.

---

# 3. Probability

## 3.1 Random variables, expectation and variance

**The idea.** A random variable is a number whose value depends on chance. Its
expectation is the long-run average; its variance is the average squared distance from
that average.

**The formulas.** $\mathbb{E}[X] = \sum_x x\,P(X = x)$ and
$\operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2]$.

**Worked.** A Bernoulli variable, 1 with probability $p = 0.2$ and 0 otherwise:
$\mathbb{E}[X] = 1 \cdot 0.2 + 0 \cdot 0.8 = 0.2$ and
$\operatorname{Var}(X) = p(1 - p) = 0.2 \cdot 0.8 = 0.16$.

**The slip.** Confusing the expectation with the most likely value. A Bernoulli variable
with $p = 0.2$ is never 0.2.

**Where used:** expected and empirical risk, L1 §2.1; the bias-variance decomposition,
L5 §5.2.

## 3.2 The Bernoulli and binomial, and the standard error of a proportion

**The idea.** Each test example is right or wrong, a Bernoulli trial. Accuracy on $m$
examples is an average of $m$ such trials, so it has a spread that shrinks with
$\sqrt{m}$.

**The formula.** Standard error of a proportion $\approx \sqrt{p(1 - p)/m}$.

**Worked.** Accuracy $p = 0.8$ on $m = 100$ examples:
$\sqrt{0.8 \cdot 0.2 / 100} = \sqrt{0.0016} = 0.04$. Another test set of the same size
could easily give 0.76 or 0.84.

**The slip.** Quoting a test score without its spread, and reading a difference smaller
than it as an improvement.

**Where used:** L1 §2.4; a test score as a measurement, L5 §2.4.

## 3.3 The normal distribution and the z-score

**The idea.** The bell curve, described by its mean and standard deviation. A z-score
says how many standard deviations a value sits from the mean.

**The formula.** $z = (x - \mu)/\sigma$. About 68% of a normal population lies within one
standard deviation, 95% within two, 99.7% within three.

**Worked.** Mean 50, standard deviation 10, value 80: $z = (80 - 50)/10 = 3$. Under a
normal curve the mass within $\pm 3$ is 0.997, so 80 is unusual.

**The slip.** Applying the "beyond three standard deviations" rule to data that are not
normal. Skewed columns have many legitimate values that far out; the interquartile rule
of section 4.3 is safer.

**Where used:** the z-score outlier rule, L2 §4.1; Gaussian Naive Bayes, L6 §4.2.

## 3.4 Conditional probability and Bayes' rule

**The idea.** Knowing something changes the chances. Bayes' rule turns "how likely is
the evidence given the cause" into "how likely is the cause given the evidence".

**The formula.**

$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

**Worked.** A condition affects 1% of people; a test detects it 90% of the time and
wrongly flags 5% of healthy people. Out of 1,000 people: $1000 \cdot 0.01 \cdot 0.9 = 9$
true positives and $1000 \cdot 0.99 \cdot 0.05 = 49.5$ false ones, so
$P(\text{ill} \mid \text{positive}) = 9 / (9 + 49.5) = 0.154$.

**The slip.** Reading 90% detection as "a positive is 90% likely to be right". When the
condition is rare, most positives are false: the base rate dominates.

**Where used:** Naive Bayes, L6 §4.1; precision on rare classes, L4 §6.2.

## 3.5 Independence, and independence given the class

**The idea.** Two events are independent when knowing one says nothing about the other.
Naive Bayes assumes something weaker and more specific: the features are independent
*once the class is known*.

**The formula.** $P(A \cap B) = P(A)\,P(B)$; conditionally,
$P(x_1, x_2 \mid y) = P(x_1 \mid y)\,P(x_2 \mid y)$.

**Worked.** Two fair coins: $P(\text{heads, heads}) = 0.5 \cdot 0.5 = 0.25$.

**The slip.** Taking zero correlation for independence; section 4.2 shows a case.

**Where used:** independence of the test set, L1 §2.3; rows that are not independent,
L5 §4.6; Naive Bayes, L6 §4.2.

## 3.6 Likelihood and maximum likelihood

**The idea.** For fixed data, the likelihood scores each parameter value by how probable
it makes what was observed. Maximum likelihood picks the best-scoring value. Taking
the logarithm turns a product over examples into a sum, with the same winner.

**The formula.** $\ell(\theta) = \sum_i \log P(y_i \mid x_i, \theta)$.

**Worked.** 7 heads in 10 tosses. Log-likelihood at $p = 0.5$: $10 \ln 0.5 = -6.931$. At
$p = 0.7$: $7 \ln 0.7 + 3 \ln 0.3 = -6.109$, higher, and $p = 0.7$ is the maximum.

**The slip.** Thinking the loss was chosen for convenience. Cross-entropy is minus the
log-likelihood of a yes/no outcome; squared error is the same for Gaussian noise.

**Where used:** why squared error, L3 §2.2; cross-entropy, L4 §3.2 and L4 §3.3.

## 3.7 Odds, log-odds and the sigmoid

**The idea.** Odds compare the chance of yes with the chance of no. Their logarithm runs
over all real numbers, so a linear model can predict it; the sigmoid turns it back into
a probability.

**The formulas.** $\text{odds} = p/(1 - p)$, $\text{log-odds} = \ln\frac{p}{1 - p}$, and
$\sigma(z) = 1/(1 + e^{-z})$ inverts it.

**Worked.** $p = 0.8$: odds $0.8/0.2 = 4$, log-odds $\ln 4 = 1.386$, and
$\sigma(1.386) = 0.8$. A coefficient of 0.693 multiplies the odds by $e^{0.693} = 2$.

**The slip.** Reading $e^{w}$ as a multiplier on the probability. It multiplies the odds;
the effect on the probability depends on where you start.

**Where used:** L4 §2.2 and L4 §2.3; reading coefficients, L4 §2.4; boosting for
classification, L7 §9.

## 3.8 Softmax

**The idea.** With several classes, give each a score, exponentiate so all are positive,
and divide by the total so they sum to one.

**The formula.** $\operatorname{softmax}(s)_k = e^{s_k} / \sum_j e^{s_j}$.

**Worked.** Scores $(2, 1, 0)$: $e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1$, total 11.107, so the
probabilities are $7.389/11.107 = 0.665$, $2.718/11.107 = 0.245$ and $1/11.107 = 0.090$.

**The slip.** Thinking softmax applies a sigmoid to each score separately. All the scores
share one denominator, which is why they add up to one.

**Where used:** L4 §10.1; ten digits, L9 §5.3.

---

# 4. Statistics

## 4.1 Mean, standard deviation, and $m$ against $m - 1$

**The idea.** The mean is the centre; the standard deviation is the typical distance from
it. Dividing by $m - 1$ instead of $m$ corrects for having estimated the mean from the same
data.

**The formulas.** $\bar{x} = \frac{1}{m}\sum_i x_i$,
$s = \sqrt{\frac{1}{m - 1}\sum_i (x_i - \bar{x})^2}$.

**Worked.** $(2, 4, 4, 4, 5, 5, 7, 9)$: sum 40, so $\bar{x} = 40/8 = 5$. Squared deviations
sum to 32: dividing by $m = 8$ gives standard deviation 2, by $m - 1 = 7$ gives 2.138.

**The slip.** Mixing the two conventions: NumPy's `std()` divides by $m$, pandas'
`.std()` by $m - 1$.

**Where used:** standardisation, L2 §5.1; the spread of fold scores, L5 §4.3.

## 4.2 Covariance and Pearson correlation

**The idea.** For each row, multiply how far it sits above or below the mean on one
column by the same on the other. If the products are mostly positive the columns rise
together. Correlation divides by the two spreads, so it lies between −1 and 1.

**The formula.**

$$r = \frac{\sum_i (u_i - \bar{u})(v_i - \bar{v})}{\sqrt{\sum_i (u_i - \bar{u})^2}\,\sqrt{\sum_i (v_i - \bar{v})^2}}$$

**Worked.** $u = (1, 2, 3)$, $v = (2, 4, 7)$, means 2 and 4.333.

| step | value |
|---|---|
| deviations of $u$ | $(-1, 0, 1)$ |
| deviations of $v$ | $(-2.333, -0.333, 2.667)$ |
| sum of products | $2.333 + 0 + 2.667 = 5$ |
| sums of squares | 2 and 12.667 |
| $r$ | $5 / (\sqrt{2}\,\sqrt{12.667}) = 0.993$ |

**The slip.** Zero correlation does not mean independence. Correlation sees only
straight-line relationships: $u = (-1, 0, 1)$ and $v = u^2 = (1, 0, 1)$ have $r = 0$,
yet $v$ is fixed by $u$. Lesson 6's pumps show it on data: the two raw readings are
almost uncorrelated within each class (−0.006 among healthy pumps, −0.049 among faulty
ones), while their squared standardised values correlate at −0.420 among the faulty
pumps.

**Where used:** exploring a dataset, L2 §2; what mean imputation does to a correlation,
L2 §3.2; Naive Bayes on the pumps, L6 §4.3; correlated trees, L7 §5.2; PCA, L8 §4.1.

## 4.3 Quartiles and the interquartile range

**The idea.** Sort the data; the quartiles cut it into four equal parts. The middle half
lies between the first and third quartiles, and its width barely moves when one value is
extreme.

**The formula.** $\text{IQR} = Q_3 - Q_1$; Tukey's rule flags values beyond
$Q_1 - 1.5\,\text{IQR}$ or $Q_3 + 1.5\,\text{IQR}$.

**Worked.** $(1, 2, 3, 4, 5, 6, 7, 8, 30)$: $Q_1 = 3$, $Q_3 = 7$, IQR 4, upper fence
$7 + 1.5 \cdot 4 = 13$. Only 30 is flagged.

**The slip.** Expecting the z-score and the IQR rules to agree. The extreme value inflates
the standard deviation it is measured with, and leaves the quartiles alone.

**Where used:** L2 §4.1 and L2 §4.2.

---

# 5. Information and impurity

## 5.1 Logarithms, surprise and cross-entropy

**The idea.** $-\ln p$ is the surprise of an event of probability $p$: near zero for the
expected, large for the unexpected. Cross-entropy is the average surprise of the truth
under the model's probabilities.

**The formula.** For one example, $L = -\ln \hat{p}_{\text{true class}}$. The entropy of a
distribution, its own average surprise, is $-\sum_k p_k \ln p_k$.

**Worked.** A model giving the true class 0.9 pays $-\ln 0.9 = 0.105$; giving it 0.1, it
pays $-\ln 0.1 = 2.303$. A fair coin has entropy $\ln 2 = 0.693$ (one bit, in base 2).

**The slip.** Thinking a confident wrong answer costs the same as a hesitant one. The
logarithm makes it cost far more, which is the point.

**Where used:** L4 §3.3; the loss in networks, L9 §4.2.

## 5.2 Gini impurity

**The idea.** Draw two examples at random from a node, with replacement: the Gini
impurity is the chance they belong to different classes.

**The formula.** $G = 1 - \sum_c p_c^2$.

**Worked.** A node with 6 of one class and 4 of the other: $1 - (0.6^2 + 0.4^2) = 1 - 0.52 = 0.48$.
A pure node scores 0; a 5–5 node scores $1 - (0.25 + 0.25) = 0.5$, the worst for two
classes.

**The slip.** Comparing the impurity of children without weighting them by size. A split
is worth the parent's impurity minus the *weighted* average of the children's.

**Where used:** L7 §2.2.

---

# 6. Penalties: the $L_1$ and $L_2$ norms of the coefficients

**The idea.** Add to the cost a charge for large coefficients. The squared $L_2$ norm
(Ridge) shrinks them all smoothly; the $L_1$ norm (Lasso) has corners on the axes and
sets some exactly to zero.

**The formulas.** $J + \lambda\lVert w\rVert_2^2$ and $J + \lambda\lVert w\rVert_1$. In
scikit-learn, `Ridge(alpha=...)` takes $2m\lambda$ for lesson 3's cost and `Lasso(alpha=...)`
takes $\lambda$.

**Worked.** $w = (3, -4)$: $\lVert w\rVert_2^2 = 9 + 16 = 25$ and $\lVert w\rVert_1 = 3 + 4 = 7$.
With $\lambda = 0.1$ the Ridge charge is $0.1 \cdot 25 = 2.5$ and the Lasso charge
$0.1 \cdot 7 = 0.7$.

**The slip.** Penalising unscaled features. The charge is a sum over coefficients, and a
coefficient's size depends on its feature's units, so the penalty would fall unevenly.

**Where used:** L3 §6.1 to L3 §6.3; the penalty in logistic regression, L4 §4.3; the
SVM's $C$, which runs opposite to $\lambda$, L6 §5.2.

---

# 7. Convolution

**The idea.** Slide a small set of weights, the kernel, along the input and take a
weighted sum at every position. The same weights everywhere: a detector for one pattern,
applied wherever it might appear.

**The formula.** In one dimension, $\text{out}_i = \sum_j k_j\, s_{i + j}$ (what deep-learning
libraries call convolution is, strictly, this cross-correlation). Output size
$\lfloor (H + 2p - f)/s \rfloor + 1$ for input $H$, kernel $f$, padding $p$, stride $s$.

**Worked.** Signal $(0, 0, 1, 1, 1, 0)$, kernel $(-1, 1)$: each output is the next value
minus the current one, giving $(0, 1, 0, 0, -1)$. It fires where the signal starts and
ends. Output length $\lfloor (6 + 0 - 2)/1 \rfloor + 1 = 5$.

**The slip.** Counting the saving in parameters as the reason convolution works. The
reason is that one example teaches the detector at every position; the saving follows.

**Where used:** L10 §3.1 and L10 §3.2; where networks went next, L9 §6.6.
