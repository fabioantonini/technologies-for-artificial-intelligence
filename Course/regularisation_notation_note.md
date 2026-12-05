# A note on $\lambda$ and scikit-learn's `alpha`

*For students of Technologies for Artificial Intelligence. Two minutes' reading.
Nothing in it changes what you have to do.*

## What was said before

Lesson 3's handout, slides, commentary and notebooks used to say that
`Ridge(alpha=0.01)` in code "is $\lambda = 0.01$" in the formulas. That was a shorthand: $\lambda$
was being used as another name for scikit-learn's `alpha` argument.

## Why it has been corrected

The two are not the same number. The course writes the regression cost as

$$J = \frac{1}{2m}\sum_{i=1}^{m}\left(\hat{y}^{(i)} - y^{(i)}\right)^2$$

and adds a penalty to it, $J + \lambda\lVert w\rVert^2$ for Ridge and
$J + \lambda\lVert w\rVert_1$ for Lasso. scikit-learn writes each estimator's cost its
own way, so its `alpha` relates to $\lambda$ differently for the two:

| Estimator | scikit-learn's `alpha` |
|---|---|
| `Ridge` | $2m\lambda$, because `Ridge` does not divide the squared errors by $2m$ |
| `Lasso` | $\lambda$, because `Lasso` divides them by $2m$ exactly as $J$ does |

(Both assume the target is in the same units throughout.) For example, lesson 3's
`Ridge(alpha=0.01)` is fitted on 21 training days, so it is
$\lambda = 0.01 / (2 \times 21) \approx 2.4 \times 10^{-4}$.

The revised material keeps the two apart: **$\lambda$** is the mathematical regularisation
strength in the formulas, and **`alpha`**, always written in code type, is the
argument you pass to scikit-learn. The Greek letter $\alpha$ still means only the learning
rate. Experiments are described by the `alpha` they actually use, so the lesson's
memorable result now reads: *`Ridge(alpha=0.01)` reduces the largest coefficient from
approximately 3.1 billion to 365.*

The same care now applies to `C` in lessons 4 and 6: a smaller `C` still means a
stronger penalty, and where an exact formula is given it says which loss it is measured
against. For `LogisticRegression`, against the mean log loss, $\lambda = 1/(2mC)$.

## What has not changed

- **The algorithms and every numerical result.** Every fit, table, figure value and
  printed number is the same as before.
- **The notebook code.** Every scikit-learn call passes the same `alpha` it always did.
- **The exercises.** Exercise 3's experiments, expected results and assessment
  criteria are unchanged by this correction, and work you have already done remains
  valid. Choosing `alpha` on a validation set *is* choosing $\lambda$, because one fixes
  the other. (A separate review of lesson 3 moved one existing request in exercise 3,
  counting your negative predictions, into task 7 and asks for the count and its
  fraction there; if your notebook already counts them, it is done.)

Only the words around the numbers changed. Handout section 6.1 of lesson 3 has the
details.
