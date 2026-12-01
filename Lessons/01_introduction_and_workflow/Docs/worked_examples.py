"""Recompute every number lesson 1 works out by hand.

    python Lessons/01_introduction_and_workflow/Docs/worked_examples.py

Run by ``tools/verify_lesson.py``. Each check reaches the handout's figure from
the raw inputs, not from the handout's own intermediate values.
"""

import math

HANDOUT = "Lessons/01_introduction_and_workflow/Docs/introduction_and_workflow.md"
checks = 0


def same(name: str, computed, printed, tolerance=5e-3) -> None:
    global checks
    checks += 1
    if abs(computed - printed) > tolerance:
        raise SystemExit(
            f"{HANDOUT}: {name}\n"
            f"    the handout prints {printed}\n"
            f"    recomputing gives  {computed}")


# ------------------------------- Section 2.4, the standard error of a score

# The inputs the handout states: notebook 1's test set and its accuracy.
n_test, accuracy = 143, 0.986

# --- 2.1, the zero-one loss lands on that accuracy --------------------------
#
# Under the zero-one loss the empirical risk is the error rate, so the score the
# notebook prints and the risk the formalism minimises are the same number read
# two ways. Reached from the counts, not from the accuracy.

mistakes = n_test - round(n_test * accuracy)
same("2.1 accuracy 0.986 is an empirical risk of 0.014",
     mistakes / n_test, 0.014, tolerance=5e-4)
same("2.1 and that is one minus the accuracy",
     1 - mistakes / n_test, accuracy, tolerance=5e-4)

standard_error = math.sqrt(accuracy * (1 - accuracy) / n_test)
same("2.4 the standard error is about one percentage point",
     standard_error, 0.010, tolerance=0.002)

# And the claim that the error falls as one over root m: quadrupling the test
# set should halve it.
same("2.4 the error falls as 1/sqrt(m)",
     math.sqrt(accuracy * (1 - accuracy) / (4 * n_test)) / standard_error,
     0.5, tolerance=1e-6)

# --- 2.4, why that formula is not admissible on these numbers ---------------
#
# The handout claims four things about the normal approximation here. Each is
# recomputed from the two raw inputs above, and the exact bound is obtained
# twice, by two methods that share no intermediate value.

correct = round(n_test * accuracy)
same("2.4 the test set holds two errors", n_test - correct, 2, tolerance=0)

same("2.4 m*p*(1-p) is about two",
     n_test * accuracy * (1 - accuracy), 2, tolerance=0.1)

same("2.4 the approximate interval runs up to 100.5%",
     accuracy + 1.96 * standard_error, 1.005, tolerance=5e-4)

# Route 1: the exact (Clopper-Pearson) interval, from scipy.
from scipy import stats  # noqa: E402  - kept local to this section

exact_low = stats.binomtest(correct, n_test).proportion_ci(method="exact")[0]
same("2.4 the exact lower bound is 95.0%", exact_low, 0.950, tolerance=5e-4)
same("2.4 the approximate interval starts at 96.7%",
     accuracy - 1.96 * standard_error, 0.967, tolerance=5e-4)
same("2.4 the exact bound sits 1.6 points below it",
     100 * (accuracy - 1.96 * standard_error - exact_low), 1.6, tolerance=0.05)

# Route 2: the same bound found from its definition, with no library beyond
# math - the p at which observing 141 or more successes out of 143 has
# probability 0.025. Bisection on that tail.
def upper_tail(p_true: float) -> float:
    """P(X >= correct) for X ~ Binomial(n_test, p_true)."""
    return sum(math.comb(n_test, k) * p_true ** k * (1 - p_true) ** (n_test - k)
               for k in range(correct, n_test + 1))


lo, hi = 0.5, 1.0
for _ in range(200):
    mid = (lo + hi) / 2
    if upper_tail(mid) < 0.025:
        lo = mid
    else:
        hi = mid
same("2.4 the exact lower bound again, from the binomial tail",
     (lo + hi) / 2, 0.950, tolerance=5e-4)
same("2.4 and the two routes agree with each other",
     (lo + hi) / 2, exact_low, tolerance=1e-6)

# ------------------------------- Section 7, why leakage answers to m, not p
#
# The handout explains the asymmetry by two growth rates. Both are checked here;
# the measured accuracies themselves are the notebook's committed output, not a
# hand-worked number.

same("7 halving the examples multiplies the noise correlation by 1.41",
     (1 / math.sqrt(100)) / (1 / math.sqrt(200)), 1.41, tolerance=5e-3)

same("7 doubling the columns multiplies the largest of them by 1.04",
     math.sqrt(2 * math.log(10000)) / math.sqrt(2 * math.log(5000)),
     1.04, tolerance=5e-3)

# ------------------------------- Section 7, the threshold the default chose
#
# The handout's caption and the deck quote what moving the threshold costs. The
# route here starts from the raw dataset and refits, so nothing is borrowed from
# the notebook's committed output - only the same seed and split.

from sklearn.datasets import load_breast_cancer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

_data = load_breast_cancer(as_frame=True)
_X_train, _X_test, _y_train, _y_test = train_test_split(
    _data.data, _data.target, test_size=0.25, random_state=42,
    stratify=_data.target)
_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42),
).fit(_X_train, _y_train)

# Column 0 is class 0, which for this dataset is `malignant`.
_p = _model.predict_proba(_X_test)[:, 0]
_malignant = (_y_test == 0).to_numpy()


def _cost(threshold: float) -> tuple[int, int]:
    """(malignancies missed, false alarms) at this threshold."""
    flagged = _p >= threshold
    return int((~flagged & _malignant).sum()), int((flagged & ~_malignant).sum())


# Two decimals, deliberately. The COUNTS below are identical under
# scikit-learn 1.3.1 (the course image) and 1.9.0 (the host toolchain); the
# third decimal of a fitted probability is not, moving 0.106 to 0.107 as the
# solver changes. So the handout quotes what survives a version bump.
same("7 the overlap: the lowest probability given to a malignancy",
     float(_p[_malignant].min()), 0.11, tolerance=5e-3)
same("7 the overlap: the highest given to a benign tumour",
     float(_p[~_malignant].max()), 0.62, tolerance=5e-3)

# The band the caption sends the reader to, and the crowd it tells them to
# ignore. The 11 benign inside the band are the same 11 that become false
# alarms at a threshold of 0.10 - which is the point of drawing this at all.
_lo, _hi = _p[_malignant].min(), _p[~_malignant].max()
_band = (_p >= _lo) & (_p <= _hi)
same("7 tumours the model was unsure about", int(_band.sum()), 12, tolerance=0)
same("7   of which malignant", int((_band & _malignant).sum()), 1, tolerance=0)
same("7   of which benign", int((_band & ~_malignant).sum()), 11, tolerance=0)
same("7 tumours it was certain about, within 0.02 of an end",
     int(((_p < 0.02) | (_p > 0.98)).sum()), 105, tolerance=0)

same("7 at the 0.5 default, malignancies missed", _cost(0.50)[0], 1, tolerance=0)
same("7 at the 0.5 default, false alarms", _cost(0.50)[1], 1, tolerance=0)
same("7 dropping to 0.10 misses nothing", _cost(0.10)[0], 0, tolerance=0)
same("7 and costs this many false alarms", _cost(0.10)[1], 11, tolerance=0)
same("7 raising to 0.90 raises no false alarm", _cost(0.90)[1], 0, tolerance=0)


def _counts(threshold: float) -> tuple[int, int, int]:
    """(true positives, false negatives, false positives), malignant positive."""
    flagged = _p >= threshold
    return (int((flagged & _malignant).sum()), int((~flagged & _malignant).sum()),
            int((flagged & ~_malignant).sum()))


# The formulas of section 7, from counts recomputed here rather than read off
# the classification report.
_tp, _fn, _fp = _counts(0.50)
same("7 at 0.5: true positives", _tp, 52, tolerance=0)
same("7 at 0.5: recall 52/53", _tp / (_tp + _fn), 0.981, tolerance=5e-4)
same("7 at 0.5: precision 52/53", _tp / (_tp + _fp), 0.981, tolerance=5e-4)
_tp, _fn, _fp = _counts(0.10)
same("7 at 0.10: recall 53/53", _tp / (_tp + _fn), 1.000, tolerance=5e-4)
same("7 at 0.10: alerts raised", _tp + _fp, 64, tolerance=0)
same("7 at 0.10: precision 53/64", _tp / (_tp + _fp), 0.828, tolerance=5e-4)
same("7 and costs this many missed malignancies", _cost(0.90)[0], 7, tolerance=0)

# ------------------------------- Section 2.3, why the selector lands in the tail
#
# Reproduced from the seed rather than read off the notebook: notebook 03 sets
# np.random.seed(42) in its setup cell and then draws X and y in that order, so
# the same two calls rebuild the identical noise matrix.

import numpy as np  # noqa: E402

np.random.seed(42)
_Xn = np.random.normal(size=(200, 5000))
_yn = np.random.randint(0, 2, size=200)

_Xc = _Xn - _Xn.mean(axis=0)
_yc = _yn - _yn.mean()
_r = (_Xc * _yc[:, None]).sum(axis=0) / np.sqrt((_Xc ** 2).sum(axis=0) * (_yc ** 2).sum())

same("2.3 the noise spread of a correlation on 200 rows",
     1 / math.sqrt(200), 0.071, tolerance=5e-4)
same("2.3   and the sample standard deviation agrees with it",
     float(_r.std()), 1 / math.sqrt(200), tolerance=5e-3)

# The top 20 by |r| is what SelectKBest(f_classif, k=20) returns: for two classes
# the F statistic is monotone in |r|, so ranking by either gives the same set.
_top20 = np.argsort(-np.abs(_r))[:20]
same("2.3 the smallest |r| among the twenty kept",
     float(np.abs(_r[_top20]).min()), 0.20, tolerance=5e-3)
same("2.3 the largest |r| among them",
     float(np.abs(_r[_top20]).max()), 0.27, tolerance=5e-3)
same("2.3   how many standard deviations out, at the near edge",
     float(np.abs(_r[_top20]).min() / _r.std()), 2.8, tolerance=5e-2)
same("2.3   and at the far edge",
     float(np.abs(_r[_top20]).max() / _r.std()), 3.9, tolerance=5e-2)

# Extreme-value scaling, by a route that never touches the sample.
same("2.3 sqrt(2 ln n) for 5000 columns", math.sqrt(2 * math.log(5000)), 4.13,
     tolerance=5e-3)
same("2.3 so the largest draw is predicted near",
     (1 / math.sqrt(200)) * math.sqrt(2 * math.log(5000)), 0.29, tolerance=5e-3)

# ------------- Sections 2.3 and 2.4, the two steps now written out
#
# 2.3: the test score is an unbiased estimate of the expected risk - measured
# by drawing many test sets for one fixed model, never by evaluating a formula.
# 2.4: and its standard error is sqrt(p(1-p)/m), measured the same way.

import numpy as np                                                      # noqa: E402

_rng1 = np.random.default_rng(20260925)
TRUE_P = 0.83                       # the model's real accuracy on D
for m_test in (100, 400, 1600):
    draws = _rng1.random((40_000, m_test)) < TRUE_P
    scored = draws.mean(axis=1)
    same(f"2.3 a test set of {m_test} is unbiased for the true accuracy",
         float(scored.mean()), TRUE_P, tolerance=2e-3)
    same(f"2.4 and its standard error is sqrt(p(1-p)/{m_test})",
         float(scored.std()), (TRUE_P * (1 - TRUE_P) / m_test) ** 0.5,
         tolerance=max(1e-3, 0.02 * (TRUE_P * (1 - TRUE_P) / m_test) ** 0.5))

# The variance of one yes/no draw, from the draws themselves.
single = (_rng1.random(1_000_000) < TRUE_P).astype(float)
same("2.4 one yes/no draw has variance p(1-p)", float(single.var()),
     TRUE_P * (1 - TRUE_P), tolerance=2e-3)

# And the handout's own example: 143 test rows at 0.986 give about one point.
same("2.4 143 rows at 0.986 give a standard error near one point",
     100 * (0.986 * (1 - 0.986) / 143) ** 0.5, 1.0, tolerance=0.15)

# ----------------------------------------- Section 2.1, the shape of the data
#
# The section now prints a row of the file, and the letters m and n are defined
# against it. Those digits are as checkable as any derived quantity, and they
# are the first thing a reader meets.
_frame = _data.frame
same("2.1 the design matrix has 569 rows", _frame.shape[0], 569, tolerance=0)
same("2.1 and 30 feature columns", _frame.shape[1] - 1, 30, tolerance=0)
for _column, _printed in (("mean radius", 17.99), ("mean texture", 10.38),
                          ("mean perimeter", 122.80), ("mean area", 1001.0)):
    same(f"2.1 the first tumour's {_column}", float(_frame[_column].iloc[0]),
         _printed, tolerance=5e-3)
same("2.1 whose label is malignant, coded 0", int(_data.target[0]), 0, tolerance=0)
same("2.1 and malignant is indeed class 0",
     float(_data.target_names[0] == "malignant"), 1.0, tolerance=0)

# ----------------------------------- Section 2.1, learning as a search
#
# The one-threshold family, searched by brute force on the training rows of the
# same seed-42 split. Written without the notebook's variable names, and scored
# by counting mistakes rather than by averaging a boolean, so it reaches the
# handout's numbers by a second route.
_r_train = _X_train["mean radius"].to_numpy()
_m_train = (_y_train == 0).to_numpy()
_sorted = sorted(set(_r_train.tolist()))
_cuts = [(a + b) / 2 for a, b in zip(_sorted, _sorted[1:])]
_mistakes = [sum((r > c) != m for r, m in zip(_r_train, _m_train)) for c in _cuts]
_best_cut = _cuts[_mistakes.index(min(_mistakes))]
same("2.1 candidate thresholds between neighbouring training values", len(_cuts), 355, tolerance=0)
same("2.1 training tumours", len(_r_train), 426, tolerance=0)
same("2.1 the threshold the search keeps", _best_cut, 15.04, tolerance=6e-3)
same("2.1 its training error", min(_mistakes) / len(_r_train), 0.108, tolerance=5e-4)
same("2.1 so training accuracy", 1 - min(_mistakes) / len(_r_train), 0.892, tolerance=5e-4)
_r_test = _X_test["mean radius"].to_numpy()
_m_test = (_y_test == 0).to_numpy()
_right = sum((r > _best_cut) == m for r, m in zip(_r_test, _m_test))
same("2.1 and test accuracy on the 143 it never saw", _right / len(_r_test), 0.888, tolerance=5e-4)
same("2.1 the full model's 0.986 is 141 of 143", 141 / 143, 0.986, tolerance=5e-4)

# The threshold rule rewritten as w1 * radius + b > 0 with w1 = 1: the intercept is
# -t. And any positive w1, with b scaled to match, labels every tumour the same way.
same("2.1 as a linear rule with w1 = 1, the intercept b = -t", -_best_cut, -15.04, tolerance=6e-3)
same("2.1 w1 = 2 needs b = -30.08", -2 * _best_cut, -30.08, tolerance=1.2e-2)
_as_w1 = [1.0 * r + (-_best_cut) > 0 for r in _r_train]
_as_w2 = [2.0 * r + (-2 * _best_cut) > 0 for r in _r_train]
same("2.1 and labels all 426 training tumours identically", float(_as_w1 == _as_w2), 1.0, tolerance=0)

# ----------------------------- Section 2.2, nested families and the solver
#
# The figure's twenty-two points, regenerated from make_figures.py's seed. The
# best training error of each family is reached twice: by numpy's scaled
# Polynomial.fit, and by a least-squares solve on a Chebyshev design matrix built
# here. The two share no intermediate value. The degree-20 and degree-21 numbers
# are a claim about np.polyfit itself, so polyfit is the route for those.
import warnings
import numpy as np
from numpy.polynomial import Polynomial, chebyshev

_rng = np.random.default_rng(3)
_x = np.sort(_rng.uniform(0, 1, 22))
_y = np.sin(2.2 * np.pi * _x) * 0.8 + _rng.normal(0, 0.22, 22)


def _best_mse(degree: int) -> float:
    route_1 = np.mean((Polynomial.fit(_x, _y, degree)(_x) - _y) ** 2)
    design = chebyshev.chebvander(2 * _x - 1, degree)
    coef = np.linalg.lstsq(design, _y, rcond=None)[0]
    route_2 = np.mean((design @ coef - _y) ** 2)
    same(f"2.2 degree {degree}: the two routes to the best fit agree", route_1, route_2, tolerance=1e-6)
    return route_1


same("2.2 best training error at degree 1", _best_mse(1), 0.259, tolerance=5e-4)
same("2.2 at degree 4", _best_mse(4), 0.054, tolerance=5e-4)
same("2.2 at degree 18", _best_mse(18), 0.014, tolerance=5e-4)
same("2.2 and degree 21 interpolates all 22 points", _best_mse(21), 0.0, tolerance=1e-9)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _poly = {d: np.mean((np.polyval(np.polyfit(_x, _y, d), _x) - _y) ** 2) for d in (20, 21)}
same("2.2 np.polyfit at degree 20", _poly[20], 0.0149, tolerance=5e-5)
same("2.2 np.polyfit at degree 21", _poly[21], 0.0152, tolerance=5e-5)
same("2.2 which is higher than at degree 20", float(_poly[21] > _poly[20]), 1.0, tolerance=0)

# ------------------------------------ Section 4, XOR with one hidden layer
#
# The three threshold units the handout writes down, run on the four inputs and
# compared with XOR computed as inequality of the two bits.
for _a in (0, 1):
    for _b in (0, 1):
        _h1 = int(_a + _b >= 0.5)
        _h2 = int(_a + _b >= 1.5)
        same(f"4 the network on ({_a}, {_b}) computes XOR", int(_h1 - _h2 >= 0.5), int(_a != _b), tolerance=0)

# --------------------------------- Section 2.4, p-hat is the measured 141/143
same("2.4 the measured accuracy p-hat", 141 / 143, accuracy, tolerance=5e-4)

# ------------------- Section 7, why the honest bar is not at 0.500
#
# The honest score is rebuilt from notebook 03's seed (the noise matrix above, its
# split and its pipeline), never read off the committed output. The "one time in
# twenty" is the exact binomial tail, and again a simulation of coin flips.
from sklearn.feature_selection import SelectKBest, f_classif  # noqa: E402

_Na, _Nb, _ya, _yb = train_test_split(_Xn, _yn, test_size=0.3, random_state=42)
_honest = make_pipeline(SelectKBest(f_classif, k=20),
                        LogisticRegression(max_iter=5000, random_state=42)).fit(_Na, _ya)
_hits = int((_honest.predict(_Nb) == _yb).sum())
same("7 the honest score is 37 right answers", _hits, 37, tolerance=0)
same("7   out of 60 test rows", len(_yb), 60, tolerance=0)
same("7   that is 0.617", _hits / len(_yb), 0.617, tolerance=5e-4)
_se_half = math.sqrt(0.5 * 0.5 / len(_yb))
same("7 the standard error of a coin flip on 60 rows", _se_half, 0.065, tolerance=5e-4)
same("7 so the honest score is 1.8 standard errors up", (_hits / 60 - 0.5) / _se_half, 1.8,
     tolerance=0.05)
_tail_60 = sum(math.comb(60, k) for k in range(_hits, 61)) / 2 ** 60
same("7 luck alone reaches it about one time in twenty", _tail_60, 1 / 20, tolerance=0.01)
_flips = np.random.default_rng(7).binomial(60, 0.5, 400_000)
same("7   and simulated coin flips agree", float((_flips >= _hits).mean()), _tail_60, tolerance=2e-3)

# ------------------- Sections 2.1 and 7: two claims stated in words
#
# Logistic regression does not minimise the number of training mistakes: the fitted
# model makes some, while a member of the same family makes none.
_fit_mistakes = int((_model.predict(_X_train) != _y_train).sum())
_looser = make_pipeline(StandardScaler(), LogisticRegression(C=1e4, max_iter=20000)).fit(_X_train, _y_train)
_loose_mistakes = int((_looser.predict(_X_train) != _y_train).sum())
same("2.1 logistic regression is not the member with the fewest training mistakes",
     float(_loose_mistakes < _fit_mistakes), 1.0, tolerance=0)

# The shortcut column of notebook 03 moves the errors, not the accuracy.
_Xs = _data.data.copy()
_srng = np.random.default_rng(42)
_Xs["biopsy_scheduled"] = np.where(_data.target == 0, 1, 0)
_flip = _srng.random(len(_Xs)) < 0.03
_Xs.loc[_flip, "biopsy_scheduled"] = 1 - _Xs.loc[_flip, "biopsy_scheduled"]
_sa, _sb, _ta, _tb = train_test_split(_Xs, _data.target, test_size=0.25, random_state=42,
                                      stratify=_data.target)
_short = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42)).fit(_sa, _ta)
same("7 with the shortcut column, right answers out of 143",
     int((_short.predict(_sb) == _tb).sum()), int((_model.predict(_X_test) == _y_test).sum()), tolerance=0)

print(f"lesson 1: {checks} hand-worked numbers recomputed, all agree")
