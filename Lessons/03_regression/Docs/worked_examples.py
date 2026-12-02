"""Recompute every number lesson 3 works out by hand.

    python Lessons/03_regression/Docs/worked_examples.py

Run by ``tools/verify_lesson.py``. It fails loudly if the handout and the
arithmetic disagree.

**The rule that makes this worth having:** each check must reach the handout's
number by a route that does not reuse the handout's intermediate values. This
file exists because a version of Section 3.2 once carried 165,200 where the data
gives 165,600 — and every figure after it was derived *correctly from the wrong
one*, so the example was internally consistent and read as careful work. A
consistency check would have passed it. Only starting again from the three
houses catches it, which is what happens below.
"""

import numpy as np

HANDOUT = "Lessons/03_regression/Docs/regression.md"
checks = 0


def same(name: str, computed, printed, tolerance=5e-3) -> None:
    global checks
    checks += 1
    if not np.allclose(computed, printed, rtol=tolerance, atol=tolerance):
        raise SystemExit(
            f"{HANDOUT}: {name}\n"
            f"    the handout prints {printed}\n"
            f"    recomputing gives  {computed}")


# ---------------------------------------------- Section 3.2, by hand

# The only inputs. Everything below is derived from these three houses.
area = np.array([80.0, 120.0, 200.0])
price = np.array([240.0, 320.0, 540.0])

X = np.column_stack([np.ones_like(area), area])
XtX, Xty = X.T @ X, X.T @ price

same("3.2 the sum of areas", XtX[0, 1], 400)
same("3.2 the sum of squared areas", XtX[1, 1], 60_800)
same("3.2 the sum of prices", Xty[0], 1_100)
same("3.2 X-transpose y, second entry", Xty[1], 165_600)
same("3.2 the determinant", np.linalg.det(XtX), 22_400)

theta = np.linalg.solve(XtX, Xty)
same("3.2 the intercept b", theta[0], 28.57, tolerance=5e-3)
same("3.2 the slope w", theta[1], 2.536, tolerance=5e-3)

# The second route the handout quotes: S_xy over S_xx. Deliberately not the
# matrix algebra above, so a slip in one cannot hide in the other.
s_xy = float(((area - area.mean()) * (price - price.mean())).sum())
s_xx = float(((area - area.mean()) ** 2).sum())
same("3.2 S_xy", s_xy, 18_933.3, tolerance=0.5)
same("3.2 S_xx", s_xx, 7_466.7, tolerance=0.5)
same("3.2 the slope, the second way", s_xy / s_xx, 2.536, tolerance=5e-3)
same("3.2 the intercept, the second way",
     price.mean() - (s_xy / s_xx) * area.mean(), 28.57, tolerance=5e-3)

# And the claim the prose makes about it.
same("3.2 how far the slope is from the true 2,400",
     100 * (theta[1] * 1000 - 2400) / 2400, 5.7, tolerance=0.2)

# ---------------------------------------------- Section 4.2, one step

# Two houses, starting from zero, learning rate 1e-5.
step_area = np.array([80.0, 200.0])
step_price = np.array([240.0, 540.0])
m = len(step_area)
error = np.zeros(m) - step_price          # predictions are 0, so error = -y

grad_w = float((error * step_area).sum() / m)
grad_b = float(error.sum() / m)
same("4.2 the gradient in w", grad_w, -63_600)
same("4.2 the gradient in b", grad_b, -390)

rate = 1e-5
same("4.2 w after one step", -rate * grad_w, 0.636)
same("4.2 b after one step", -rate * grad_b, 0.0039)
same("4.2 how much further w moved than b",
     (-rate * grad_w) / (-rate * grad_b), 163, tolerance=1.0)

# ---------------- 3.2 and 7.2, the same coefficient asked two questions
#
# Reached from the generator, not from the notebook's printed output. The
# handout once claimed the one-feature fit on 450 houses gives 2,410; it gives
# 2,785, and the difference is the whole point of the passage.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Notebooks"))
from housing_data import (RANDOM_STATE, TRUE_COEFFICIENTS,          # noqa: E402
                          load_housing)
from sklearn.model_selection import train_test_split                # noqa: E402

houses = load_housing()
features = list(TRUE_COEFFICIENTS)
X_train, _, y_train, _ = train_test_split(
    houses[features], houses["price"], test_size=0.25, random_state=RANDOM_STATE)


def least_squares(frame, target):
    design = np.column_stack([np.ones(len(frame)), np.asarray(frame, float)])
    return np.linalg.solve(design.T @ design, design.T @ np.asarray(target, float))


area_alone = least_squares(X_train[["area_sqm"]], y_train)[1]
area_with_five = least_squares(X_train[features], y_train)[1]

same("3.2 area alone on 450 houses overshoots to 2,785", area_alone, 2_785, tolerance=1)
same("3.2 and all six features recover 2,421", area_with_five, 2_421, tolerance=1)
same("3.2 so the one-feature answer is 16% high",
     (area_alone - 2_400) / 24, 16.1, tolerance=0.2)
same("3.2 while the three-house answer was only 5.7% high",
     (2_536 - 2_400) / 24, 5.7, tolerance=0.1)

# The reason: area stands in for the two features it is correlated with, and
# both of those genuinely raise the price.
correlations = houses[features].corr()["area_sqm"]
same("3.2 area correlates with bedrooms at 0.77", correlations["bedrooms"], 0.77,
     tolerance=5e-3)
same("3.2 and with bathrooms at 0.49", correlations["bathrooms"], 0.49, tolerance=5e-3)
for absorbed in ("bedrooms", "bathrooms"):
    assert TRUE_COEFFICIENTS[absorbed] > 0, \
        "3.2 argues the omitted features push the area coefficient UP"

# ------------- 1, 4.2 and 7.2, claims the independent review checked
#
# Section 1: the floor at 25,000 euros changes 9 of the 600 prices (the review
# found the generator's comment claiming one row in five hundred).
same("1 the price floor changes 9 of 600 prices", int((houses["price"] == 25_000).sum()), 9)

# Section 4.2: after notebook 1's 4,000 iterations the intercept is -1,350.9,
# and the slope gradient descent reports, 2,368.6, is the best slope for THAT
# intercept: the slope sits on the valley floor, not at the exact answer.
_x = X_train["area_sqm"].to_numpy(float)
_y = y_train.to_numpy(float)
_b_gd = -1_350.9
same("4.2 the best slope for the current intercept is 2,369",
     ((_y - _b_gd) * _x).sum() / (_x * _x).sum(), 2_368.6, tolerance=0.5)
same("4.2 which is 15% short of the exact 2,785",
     100 * (1 - 2_368.6 / area_alone), 15.0, tolerance=0.1)

# Section 7.2: the plot measures overlap with area only; age and distance
# overlap with each other.
same("7.2 age and distance correlate -0.43",
     houses[features].corr().loc["age_years", "distance_km"], -0.43, tolerance=5e-3)

# ------------- 4.3 and 4.4, the contraction factor and the iteration count
#
# Sections 4.3 and 4.4 now derive two things the handout used to assert: that
# one step multiplies the distance to the minimum by (1 - alpha*c), and that the
# iteration count grows in proportion to the condition number. Neither check
# evaluates those formulas - both run the actual descent and measure what it
# does, which is the only route that could contradict the algebra.

def descend(curvatures, alpha, steps, start=1.0):
    """Gradient descent on J = sum of c_j (theta_j - 0)^2 / 2, from theta = 1."""
    theta = np.full(len(curvatures), float(start))
    path = [theta.copy()]
    for _ in range(steps):
        theta = theta - alpha * np.asarray(curvatures) * theta
        path.append(theta.copy())
    return np.array(path)

c = 4.0
for alpha, printed in ((0.05, 1 - 0.05 * c), (0.2, 1 - 0.2 * c),
                       (0.5, 1 - 0.5 * c)):
    path = descend([c], alpha, 6)
    ratio = path[3, 0] / path[2, 0] if path[2, 0] else 0.0
    same(f"4.3 one step at alpha={alpha} multiplies the error by {printed:+.2f}",
         ratio, printed, tolerance=1e-9)

# alpha = 1/c lands on the minimum in a single step.
same("4.3 alpha = 1/c arrives in one step", float(descend([c], 1 / c, 1)[1, 0]),
     0.0, tolerance=1e-12)

# alpha = 2/c flips sign and keeps its size; just above it, the error grows.
edge = descend([c], 2 / c, 9)[:, 0]
same("4.3 alpha = 2/c oscillates without shrinking", float(np.abs(edge).max()),
     1.0, tolerance=1e-12)
same("4.3 and it really does change sign each step",
     float(np.sign(edge[3] * edge[4])), -1.0, tolerance=1e-12)
same("4.3 just past 2/c the error grows instead",
     float(abs(descend([c], 2.1 / c, 20)[-1, 0]) > 1), 1.0, tolerance=0)

# 4.4: spend the largest safe rate on the steep direction and count the steps
# the shallow one needs to shrink by a factor e. The claim is t is about kappa.
for kappa in (10, 100, 1000):
    c_max, c_min = 1.0, 1.0 / kappa
    path = descend([c_max, c_min], 1 / c_max, 4 * kappa)
    slow = np.abs(path[:, 1])
    reached = int(np.argmax(slow < 1 / np.e))
    same(f"4.4 at a condition number of {kappa}, e-folding takes about kappa steps",
         reached / kappa, 1.0, tolerance=0.05)

# ------------------- 4.4, what the curvatures are, worked on two houses
#
# Section 4.4 says c_max and c_min are the extreme eigenvalues of X'X/m. The two
# houses of 4.2 are checked twice: by the trace-and-determinant argument the
# handout uses, and by numpy's eigensolver, which shares nothing with it.

two = np.array([[1.0, 80.0], [1.0, 200.0]])
hessian = two.T @ two / 2
same("4.4 the two-house Hessian is [[1, 140], [140, 23,200]]",
     hessian, np.array([[1.0, 140.0], [140.0, 23_200.0]]), tolerance=1e-12)
same("4.4 its trace is 23,201", np.trace(hessian), 23_201, tolerance=1e-12)
same("4.4 its determinant is 3,600", np.linalg.det(hessian), 3_600, tolerance=1e-9)
low, high = np.linalg.eigvalsh(hessian)
same("4.4 c_max is about 23,200.8", high, 23_200.8, tolerance=1e-5)
same("4.4 c_min is about 0.155", low, 0.155, tolerance=5e-3)
same("4.4 and c_min is the determinant over c_max", 3_600 / high, low, tolerance=1e-9)
same("4.4 so kappa is about 150,000", high / low, 150_000, tolerance=5e-3)
same("4.4 4.2's rate of 1e-5 is below 2/c_max, about 8.6e-5",
     2 / high / 1e-5, 8.6, tolerance=5e-3)
assert 1e-5 < 2 / high, "4.4 says 4.2's learning rate cannot diverge"
_, vectors = np.linalg.eigh(hessian)
assert abs(vectors[1, 1]) > 0.9999 and abs(vectors[0, 0]) > 0.9999, \
    "4.4 says the steep direction is almost exactly w and the shallow one b"
area = np.array([80.0, 200.0])
round_bowl = np.column_stack([np.ones(2), (area - area.mean()) / area.std()])
same("4.4 standardised, the two areas become -1 and +1", round_bowl[:, 1],
     np.array([-1.0, 1.0]), tolerance=1e-12)
same("4.4 and H becomes the identity", round_bowl.T @ round_bowl / 2, np.eye(2),
     tolerance=1e-12)

# ----------------------- 4.4, the housing table, by two routes per number
#
# Each kappa is computed from the singular values (cond squared) and again from
# the eigenvalues of X'X, the two routes the handout names. The design matrix
# carries the column of ones, as Section 3.1's does.

from sklearn.preprocessing import PolynomialFeatures, StandardScaler   # noqa: E402
from housing_data import load_with_collinearity                       # noqa: E402


def with_ones(columns):
    return np.column_stack([np.ones(len(columns)), columns])


def kappa_by_eigenvalues(design):
    values = np.linalg.eigvalsh(design.T @ design)
    return values.max() / values.min()


six = np.asarray(houses[features], float)
widened = load_with_collinearity()
rows = {
    "as recorded": with_ones(six),
    "standardised": with_ones(StandardScaler().fit_transform(six)),
    "plus area_sqft": with_ones(StandardScaler().fit_transform(
        np.asarray(widened[features + ["area_sqft"]], float))),
}
for name, cond_printed, kappa_printed in (("as recorded", 654, 428_000),
                                          ("standardised", 3.4, 11.4),
                                          ("plus area_sqft", 2_286, 5.2e6)):
    design = rows[name]
    same(f"4.4 {name}: np.linalg.cond(X) is {cond_printed}",
         np.linalg.cond(design), cond_printed, tolerance=0.01)
    same(f"4.4 {name}: kappa is {kappa_printed:,}",
         np.linalg.cond(design) ** 2, kappa_printed, tolerance=0.01)
    same(f"4.4 {name}: and the eigenvalue route agrees",
         kappa_by_eigenvalues(design), np.linalg.cond(design) ** 2, tolerance=1e-4)

kappa = {name: np.linalg.cond(design) ** 2 for name, design in rows.items()}
same("4.4 standardising divides kappa by about 37,000",
     kappa["as recorded"] / kappa["standardised"], 37_000, tolerance=0.02)
same("4.4 adding area_sqft multiplies kappa by about 460,000",
     kappa["plus area_sqft"] / kappa["standardised"], 460_000, tolerance=0.02)
same("4.4 the bound kappa ln 1000 is about 6.9 kappa", np.log(1000), 6.9,
     tolerance=0.01)

# The iteration counts. These run the descent itself: one step is the affine map
# theta -> theta - alpha (H theta - g), written as a matrix on (theta, 1), and t
# steps are that matrix to the power t. The exact solution enters only the
# stopping test, never the steps.

prices = np.asarray(houses["price"], float)


def iterations_to_a_thousandth(design):
    m, n = design.shape
    hessian = design.T @ design / m
    alpha = 1 / np.linalg.eigvalsh(hessian).max()
    step = np.eye(n + 1)
    step[:n, :n] -= alpha * hessian
    step[:n, n] = alpha * design.T @ prices / m
    start = np.zeros(n + 1)
    start[n] = 1.0
    exact = np.linalg.lstsq(design, prices, rcond=None)[0]

    def close(t):
        theta = (np.linalg.matrix_power(step, t) @ start)[:n]
        return np.linalg.norm(theta - exact) < 1e-3 * np.linalg.norm(exact)

    high = 1
    while not close(high):
        high *= 2
    low = high // 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if close(middle) else (middle, high)
    return high


raw_steps = iterations_to_a_thousandth(rows["as recorded"])
scaled_steps = iterations_to_a_thousandth(rows["standardised"])
same("4.4 as recorded, descent takes 2.9 million iterations", raw_steps, 2.9e6,
     tolerance=0.02)
same("4.4 the bound allowed about 3.0 million",
     kappa["as recorded"] * np.log(1000), 3.0e6, tolerance=0.02)
assert raw_steps <= kappa["as recorded"] * np.log(1000), "4.4 says it is a bound"
same("4.4 standardised, it takes 56", scaled_steps, 56, tolerance=0)
same("4.4 inside a bound of about 79",
     kappa["standardised"] * np.log(1000), 79, tolerance=0.01)

# ------------- 6.4, what the penalty does to the conditioning of degree 12
#
# Rebuilt from the generator, and read off the singular values rather than the
# eigenvalues of X'X: at this conditioning the smallest eigenvalue computed
# directly is numerical noise, which would be an embarrassing way to get a
# number wrong in a passage about numerical conditioning.

poly_rng = np.random.default_rng(42)
temps = poly_rng.uniform(-5, 35, 30)
usage = 240 + 1.15 * (temps - 18) ** 2 + poly_rng.normal(0, 22, 30)
t_fit, _, _, _ = train_test_split(temps, usage, test_size=0.3, random_state=42)

powers = PolynomialFeatures(12, include_bias=False).fit_transform(t_fit.reshape(-1, 1))
scaled = StandardScaler().fit_transform(powers)
design = np.column_stack([np.ones(len(scaled)), scaled])

same("6.4 the degree-12 design has 21 rows", design.shape[0], 21, tolerance=0)
same("6.4 and 13 columns", design.shape[1], 13, tolerance=0)
same("6.4 it is full rank, so nothing is singular",
     np.linalg.matrix_rank(design), 13, tolerance=0)

singular = np.linalg.svd(design, compute_uv=False)
same("6.4 np.linalg.cond returns 4.2e9",
     singular.max() / singular.min() / 1e9, 4.2, tolerance=0.01)
same("6.4 so kappa, its square, is 1.8e19",
     (singular.max() / singular.min()) ** 2 / 1e19, 1.8, tolerance=0.03)

eigenvalues = np.linalg.svd(scaled, compute_uv=False) ** 2
same("6.4 the penalty table starts at 1.8e19",
     (eigenvalues.max() / eigenvalues.min()) / 1e19, 1.8, tolerance=0.03)
for penalty, printed in ((0.01, 23_100), (1.0, 232), (100.0, 3.3)):
    same(f"6.4 a penalty of {penalty} brings that to {printed:,}",
         (eigenvalues.max() + penalty) / (eigenvalues.min() + penalty), printed,
         tolerance=0.02)
same("6.4 fifteen orders of magnitude",
     np.log10((eigenvalues.max() / eigenvalues.min())
              / ((eigenvalues.max() + 0.01) / (eigenvalues.min() + 0.01))), 15,
     tolerance=0.02)

same("6.4 the largest coefficient moved by a factor of 12,500 across stacks",
     3_097_038_010 / 247_514 / 1_000, 12.5, tolerance=0.01)

# ---------------------------------------------- Section 6.4, the ridge table

# The table Section 6.4 prints, refitted from the same seed the data came from
# rather than transcribed. It is checked here because the row it does not have —
# "no penalty" — is the one that moves with the linear-algebra backend, and a
# claim written against an older stack survived four artefacts unnoticed: that
# lambda = 100 was "worse than no penalty at all". It is not. At 24,656 the
# unpenalised fit is two orders of magnitude worse than the most over-penalised
# row in the table, so the comparison below anchors on the *best* penalty.
from sklearn.linear_model import LinearRegression, Ridge                # noqa: E402
from sklearn.metrics import mean_squared_error                          # noqa: E402
from sklearn.pipeline import make_pipeline                              # noqa: E402

r_train, r_test, u_train, u_test = train_test_split(
    temps, usage, test_size=0.3, random_state=42)


def ridge_row(estimator):
    model = make_pipeline(
        PolynomialFeatures(12, include_bias=False), StandardScaler(), estimator
    ).fit(r_train.reshape(-1, 1), u_train)
    rmse = lambda t, u: mean_squared_error(u, model.predict(t.reshape(-1, 1))) ** 0.5
    return (rmse(r_train, u_train), rmse(r_test, u_test),
            float(np.abs(model[-1].coef_).max()))


table = {"none": ridge_row(LinearRegression())}
for penalty in (0.01, 1.0, 100.0):
    table[penalty] = ridge_row(Ridge(alpha=penalty))

for row, (train, test, largest) in zip(
        ("none", 0.01, 1.0, 100.0),
        ((13.6, 24_655.7, 3_097_038_010), (18.0, 22.8, 365),
         (44.5, 105.2, 156), (96.0, 227.6, 6))):
    label = "no penalty" if row == "none" else f"a penalty of {row}"
    same(f"6.4 {label}, training RMSE", table[row][0], train, tolerance=0.05)
    same(f"6.4 {label}, test RMSE", table[row][1], test,
         tolerance=max(test * 2e-3, 0.05))
    same(f"6.4 {label}, largest coefficient", table[row][2], largest,
         tolerance=max(abs(largest) * 2e-3, 0.5))

# The two claims the prose draws from the table, each stated as the comparison
# it actually makes rather than as a transcribed number.
same("6.4 a penalty of 0.01 is a thousandfold improvement in test error",
     table["none"][1] / table[0.01][1] / 1_000, 1.08, tolerance=0.05)
same("6.4 over-penalising costs tenfold against the best penalty",
     table[100.0][1] / table[0.01][1] / 10, 1.0, tolerance=0.05)
if table[100.0][1] >= table["none"][1]:
    raise SystemExit(
        f"{HANDOUT}: 6.4 the prose may again say lambda = 100 is worse than no\n"
        f"    penalty; on this stack it is {table['none'][1]:,.0f} against "
        f"{table[100.0][1]:,.1f}, which is better, not worse")
checks += 1


# ------------------- 6.1 and 6.2, scikit-learn's alpha against the course's lambda
#
# The handout states Ridge alpha = 2 m lambda and Lasso alpha = lambda for the
# cost J = SSE / (2m). Neither conversion is evaluated here as a formula: Ridge
# is solved from the course's own cost by the centred closed form of 6.2, and
# compared with what scikit-learn's Ridge(alpha=0.01) returns on the same
# degree-12 design; Lasso is tested by the optimality conditions of J + lambda
# |w|_1 at the coefficients scikit-learn's Lasso(alpha=lambda) returns.
m_poly = len(r_train)
same("6.1 the degree-12 fit has 21 training days", m_poly, 21, tolerance=0)
lam_poly = 0.01 / (2 * m_poly)
same("6.1 Ridge(alpha=0.01) on 21 days is lambda = 0.01/42 = 2.4e-4",
     lam_poly / 1e-4, 2.4, tolerance=0.03)

poly_scaled = StandardScaler().fit_transform(
    PolynomialFeatures(12, include_bias=False).fit_transform(r_train.reshape(-1, 1)))
x_mean, y_mean = poly_scaled.mean(axis=0), u_train.mean()
X_c, y_c = poly_scaled - x_mean, u_train - y_mean
w_course = np.linalg.solve(X_c.T @ X_c + 2 * m_poly * lam_poly * np.eye(X_c.shape[1]),
                           X_c.T @ y_c)
b_course = y_mean - x_mean @ w_course
by_sklearn = Ridge(alpha=0.01).fit(poly_scaled, u_train)
same("6.2 the centred closed form at 2m*lambda equals Ridge(alpha=0.01)",
     np.max(np.abs(w_course - by_sklearn.coef_)) / np.max(np.abs(by_sklearn.coef_)), 0,
     tolerance=1e-6)
same("6.2 and its intercept, from the means", b_course, by_sklearn.intercept_, tolerance=1e-6)
same("6.4 Ridge(alpha=0.01) leaves a largest coefficient of 365",
     np.abs(w_course).max(), 365, tolerance=0.5)
same("6.4 from approximately 3.1 billion", table["none"][2] / 1e9, 3.1, tolerance=0.01)

from sklearn.linear_model import Lasso                                  # noqa: E402

X_tr, _, y_tr, _ = train_test_split(houses[features], houses["price"], test_size=0.25,
                                    random_state=RANDOM_STATE)
Z = StandardScaler().fit_transform(X_tr)
Z_c, p_c = Z - Z.mean(axis=0), (y_tr - y_tr.mean()).to_numpy(float)
for lam_lasso, kept in ((1_000, 6), (10_000, 5)):
    w_l = Lasso(alpha=lam_lasso, max_iter=20_000, tol=1e-10).fit(Z, y_tr).coef_
    gradient = Z_c.T @ (Z_c @ w_l - p_c) / len(Z_c)        # of J = SSE / (2m)
    on = np.abs(w_l) > 1e-8
    violation = max(np.max(np.abs(gradient[on] + lam_lasso * np.sign(w_l[on])), initial=0),
                    np.max(np.abs(gradient[~on]), initial=0) - lam_lasso)
    same(f"6.1 Lasso(alpha={lam_lasso:,}) solves J + lambda |w|_1 at lambda = alpha",
         violation / lam_lasso, 0, tolerance=1e-4)
    same(f"6.5 and keeps {kept} features", int(on.sum()), kept, tolerance=0)

same("7.3 Ridge(alpha=10) on 450 rows is lambda = 10/900 = 0.011",
     10 / (2 * len(X_tr)), 0.011, tolerance=0.001)


# ------------------------------- Section 2.4, the baseline and what R^2 is
#
# The section reports two RMSEs and a ratio. Rebuilt here from the generator and
# from the definition of R^2 - never from sklearn's r2_score, so that the
# notebook's library call and this check are two independent routes.
_, X_held, _, y_held = train_test_split(
    houses[features], houses["price"], test_size=0.25, random_state=RANDOM_STATE)

_coefficients = least_squares(X_train[features], y_train)
_fitted = _coefficients[0] + np.asarray(X_held, float) @ _coefficients[1:]
_truth = np.asarray(y_held, float)
_mean_only = np.full_like(_truth, y_train.mean())


def _rmse(prediction):
    return float(np.sqrt(((_truth - prediction) ** 2).mean()))


same("2.4 always predicting the mean costs 96,440 euros", _rmse(_mean_only), 96_440,
     tolerance=30)
same("2.4 against the fitted model's 20,341", _rmse(_fitted), 20_341, tolerance=10)

_ss_residual = float(((_truth - _fitted) ** 2).sum())
_ss_total = float(((_truth - _truth.mean()) ** 2).sum())
same("2.4 so R^2 is 0.956", 1 - _ss_residual / _ss_total, 0.956, tolerance=5e-4)

# And the claim the section makes about R^2 being tied to the test set it was
# measured on: keep the model, score it on the narrower half of the houses, and
# R^2 must fall while the euros barely move.
_narrow = np.abs(_truth - _truth.mean()) < 0.5 * np.std(_truth)
_narrow_rmse = float(np.sqrt(((_truth[_narrow] - _fitted[_narrow]) ** 2).mean()))
_narrow_r2 = float(1 - (((_truth[_narrow] - _fitted[_narrow]) ** 2).sum()
                        / ((_truth[_narrow] - _truth[_narrow].mean()) ** 2).sum()))
same("2.4 the narrower half holds 55 of the 150 test houses", int(_narrow.sum()), 55,
     tolerance=0)
same("2.4 on them R^2 falls to 0.448", _narrow_r2, 0.448, tolerance=5e-4)
same("2.4 while the RMSE improves, to 18,661", _narrow_rmse, 18_661, tolerance=10)

# 2.3: the three houses' errors, and what halving the smallest or the largest
# does to the squared-error cost.
errors = np.array([-3_000.0, 13_000.0, -15_000.0])
cost = (errors ** 2).sum()
same("2.3 the small error's share of the cost", 100 * 3_000 ** 2 / cost, 2, tolerance=0.3)
for k, printed in ((0, 1.7), (2, 42)):
    halved = errors.copy(); halved[k] /= 2
    same(f"2.3 halving error {k} cuts the cost by", 100 * (1 - (halved ** 2).sum() / cost),
         printed, tolerance=0.05 if printed == 1.7 else 0.5)

print(f"lesson 3: {checks} hand-worked numbers recomputed, all agree")
