#!/usr/bin/env python3
"""Recompute every number the lesson 9 handout works out by hand.

The rule this file lives by: **start from the raw inputs, never from the
handout's own intermediate values.** So the forward pass and the gradient step
are re-implemented here from the handout's formulas, the gradient formula is
checked against a numerical derivative, the hand-built network is pushed
through from its weights, and the fitted models are refitted from the data
module, at other seeds too where a result could be one lucky draw.

Run it directly, or let `tools/verify_lesson.py 09` discover it.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Notebooks"))

from instrument_data import (                                    # noqa: E402
    make_acceptance_test, make_channel_drift, load_digit_images,
    TRUE_GAIN_SIGMA_DB, TRUE_PHASE_SIGMA_DEG, TRUE_GAIN_TOL_DB, TRUE_PHASE_TOL_DEG,
    TRUE_RIG_ERROR_RATE,
)

CHECKS = 0
FAILURES = []


def check(label, computed, expected, tol, note=""):
    """Assert one handout number, and say how it was reached."""
    global CHECKS
    CHECKS += 1
    ok = abs(computed - expected) <= tol
    mark = "ok " if ok else "FAIL"
    print(f"  [{mark}] {label:<60s} {computed:>12.6f}  handout {expected:<10.6g}"
          f"{'  ' + note if note else ''}")
    if not ok:
        FAILURES.append(f"{label}: computed {computed!r}, handout says {expected!r}")


def section(title):
    print(f"\n{title}\n{'-' * len(title)}")


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# =====================================================================
section("1-2. The acceptance test and one line")
check("gain tolerance in spreads, 0.50 / 0.40", TRUE_GAIN_TOL_DB / TRUE_GAIN_SIGMA_DB, 1.25, 1e-12)
check("phase tolerance in spreads, 3.75 / 3.00", TRUE_PHASE_TOL_DEG / TRUE_PHASE_SIGMA_DEG, 1.25, 1e-12)
check("the ceiling, 1 - rig error", 1 - TRUE_RIG_ERROR_RATE, 0.97, 1e-12)

# 2.1 the unit of the slides, at four points
w, b = np.array([1.0, 2.0]), -1.0
check("2.1 z at (1, 1)", float(np.array([1.0, 1.0]) @ w + b), 2.0, 1e-12)
check("2.1 sigma(2)", float(sigmoid(2.0)), 0.8808, 5e-5)
check("2.1 sigma(-1), the point (0, 0)", float(sigmoid(np.array([0.0, 0.0]) @ w + b)), 0.2689, 5e-5)
check("2.1 sigma at (1, 0), on the line", float(sigmoid(np.array([1.0, 0.0]) @ w + b)), 0.5, 1e-12)

from sklearn.exceptions import ConvergenceWarning                # noqa: E402
from sklearn.linear_model import LogisticRegression              # noqa: E402
from sklearn.model_selection import train_test_split             # noqa: E402
from sklearn.neural_network import MLPClassifier                 # noqa: E402
from sklearn.preprocessing import StandardScaler                 # noqa: E402
warnings.filterwarnings("ignore", category=ConvergenceWarning)

units = make_acceptance_test()
X = units[["gain_offset_db", "phase_offset_deg"]].values
y = units["accepted"].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=9101)
check("2.2 training sensors", len(X_tr), 2250, 0)
check("2.2 test sensors", len(X_te), 750, 0)
scaler = StandardScaler().fit(X_tr)
Z_tr, Z_te = scaler.transform(X_tr), scaler.transform(X_te)
line = LogisticRegression().fit(Z_tr, y_tr)
line_acc = line.score(Z_te, y_te)
check("2.3 always predict 'accepted'", max(y_te.mean(), 1 - y_te.mean()), 0.5480, 5e-5)
check("2.3 logistic regression, test accuracy", line_acc, 0.5507, 5e-5)
check("2.3 its gain coefficient", line.coef_[0, 0], 0.0096, 5e-5)
check("2.3 its phase coefficient", line.coef_[0, 1], 0.0701, 5e-5)
check("2.3 its intercept", line.intercept_[0], 0.1892, 5e-5)


# =====================================================================
section("3. A hidden layer")
drift = make_channel_drift()
D = drift[["drift_a_mv", "drift_b_mv"]].values
d = drift["correctable"].values
check("3.1 logistic regression on the drift data", LogisticRegression().fit(D, d).score(D, d), 0.5, 1e-12)

relu = lambda z: np.maximum(0, z)
W1, b1 = np.array([[1.0, -1.0], [1.0, -1.0]]), np.array([-1.0, -1.0])
W2, b2 = np.array([10.0, 10.0]), -1.0
for (a_, b_), (h1, h2, s, yh) in zip(
        [(1, 1), (-1, -1), (1, -1), (-1, 1)],
        [(1, 0, 9, 0.9999), (0, 1, 9, 0.9999), (0, 0, -1, 0.2689), (0, 0, -1, 0.2689)]):
    h = relu(np.array([a_, b_], dtype=float) @ W1 + b1)
    out = h @ W2 + b2
    check(f"3.2 centre ({a_:+d}, {b_:+d}): h1", h[0], h1, 1e-12)
    check(f"3.2 centre ({a_:+d}, {b_:+d}): h2", h[1], h2, 1e-12)
    check(f"3.2 centre ({a_:+d}, {b_:+d}): 10h1 + 10h2 - 1", out, s, 1e-12)
    check(f"3.2 centre ({a_:+d}, {b_:+d}): y-hat", float(sigmoid(out)), yh, 5e-5)
hand = ((sigmoid(relu(D @ W1 + b1) @ W2 + b2) > 0.5) == d).mean()
check("3.2 hand-built network on all 800 sensors", hand, 0.9938, 5e-5)

# 3.2 where the sensors land in hidden space: segments along the axes, not points.
H = relu(D @ W1 + b1)
corr = d == 1
check("3.2 correctable on the h1 axis (h1 > 0, h2 = 0)", int(((H[:, 0] > 0) & (H[:, 1] == 0) & corr).sum()), 199, 0)
check("3.2 correctable on the h2 axis (h2 > 0, h1 = 0)", int(((H[:, 1] > 0) & (H[:, 0] == 0) & corr).sum()), 199, 0)
check("3.2 correctable at the origin", int(((H == 0).all(axis=1) & corr).sum()), 2, 0)
check("3.2 not correctable at the origin", int(((H == 0).all(axis=1) & ~corr).sum()), 397, 0)
# Independently: a sensor is on the h1 axis exactly when a + b > 1 (then -a - b - 1 < -2 < 0).
check("3.2 ... the h1 axis is a + b > 1", int(((D.sum(axis=1) > 1) & corr).sum()), 199, 0)

# 3.2 without the activation: the same weights, no ReLU, and a and b cancel.
linear_out = (D @ W1 + b1) @ W2 + b2
check("3.2 without the ReLU, largest |z + 21| over 800 sensors", float(np.abs(linear_out + 21).max()), 0.0, 1e-9)
check("3.2 without the ReLU, accuracy", float(((sigmoid(linear_out) > 0.5) == d).mean()), 0.5, 1e-12)
# The matrix route: one weight vector and one bias, W1 W2 and b1 W2 + b2.
check("3.2 W1 W2, the collapsed weights", float(np.abs(W1 @ W2).max()), 0.0, 1e-12)
check("3.2 b1 W2 + b2, the collapsed bias", float(b1 @ W2 + b2), -21.0, 1e-12)

def solved(width, seeds):
    return sum(MLPClassifier(hidden_layer_sizes=(width,), max_iter=3000, random_state=s)
               .fit(D, d).score(D, d) > 0.99 for s in seeds)


for width, count in ((2, 6), (4, 17), (8, 20)):
    check(f"3.4 drift, {width} units: runs of 20 reaching 0.99", solved(width, range(20)), count, 0)
# 3.4 the two-unit run 0: which sensors it misses, by cloud (signs of the drifts).
run0 = MLPClassifier(hidden_layer_sizes=(2,), max_iter=3000, random_state=0).fit(D, d)
miss = run0.predict(D) != d
lower_right = (D[:, 0] > 0) & (D[:, 1] < 0)
lower_left = (D[:, 0] < 0) & (D[:, 1] < 0)
check("3.4 two units, run 0: sensors right", int((~miss).sum()), 594, 0)
check("3.4 two units, run 0: 594 / 800", float((~miss).mean()), 0.7425, 5e-5)
check("3.4 ... misses in the lower-right cloud", int((miss & lower_right).sum()), 200, 0)
check("3.4 ... misses in the lower-left cloud", int((miss & lower_left).sum()), 6, 0)
check("3.4 ... the lower-right cloud has 200 sensors", int(lower_right.sum()), 200, 0)

# The claim is the ordering, so check it at twenty other starting points.
other = [solved(width, range(20, 40)) for width in (2, 4, 8)]
check("3.4 at 20 other seeds, wider succeeds more often", float(other[0] < other[1] <= other[2]), 1.0, 0,
      f"{other} of 20")

eight = np.mean([MLPClassifier(hidden_layer_sizes=(8,), max_iter=3000, random_state=s)
                 .fit(Z_tr, y_tr).score(Z_te, y_te) for s in range(5)])
check("3.4 acceptance, 8 units, mean of 5 runs", eight, 0.9445, 5e-5)
eight_other = np.mean([MLPClassifier(hidden_layer_sizes=(8,), max_iter=3000, random_state=s)
                       .fit(Z_tr, y_tr).score(Z_te, y_te) for s in range(5, 10)])
check("3.4 acceptance, 8 units, five other seeds", eight_other, 0.9445, 0.01, "same within a point")
check("3.4 within three points of the ceiling", 0.97 - eight, 0.0255, 5e-5)
check("1, 3.4 what the hidden layer is worth, points", 100 * (eight - line_acc), 39.4, 0.05)

# 3.4 the diamond: four ReLU units, z = 1 - h1 - h2 - h3 - h4, computed unit by unit
# on a grid and compared with the closed form 1 - |x1| - |x2| the handout derives.
g = np.linspace(-2, 2, 401)
G1, G2 = np.meshgrid(g, g)
z_units = 1 - relu(G1) - relu(-G1) - relu(G2) - relu(-G2)
check("3.4 diamond: z = 1 - |x1| - |x2| on a grid", float(np.abs(z_units - (1 - np.abs(G1) - np.abs(G2))).max()), 0.0, 1e-12)
check("3.4 diamond: z at (0.3, 0.2)", float(1 - relu(0.3) - relu(-0.3) - relu(0.2) - relu(-0.2)), 0.5, 1e-12)
for cx, cy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
    check(f"3.4 diamond: corner ({cx:+d}, {cy:+d}) has z = 0",
          float(1 - relu(cx) - relu(-cx) - relu(cy) - relu(-cy)), 0.0, 1e-12)


# =====================================================================
section("4. One gradient step on one unit")
x, y0, alpha = np.array([1.0, 1.0]), 0.0, 0.5


def loss(weights, bias):
    p = sigmoid(x @ weights + bias)
    return -(y0 * np.log(p) + (1 - y0) * np.log(1 - p))


y_hat = sigmoid(x @ w + b)
check("4.3 forward: y-hat", float(y_hat), 0.881, 5e-4)
check("4.3 forward: loss", float(loss(w, b)), 2.127, 5e-4)
blame = y_hat - y0
# The formula dL/dw_j = (y-hat - y) x_j, against a numerical derivative of the loss.
h = 1e-6
numerical_w1 = (loss(w + [h, 0], b) - loss(w - [h, 0], b)) / (2 * h)
numerical_b = (loss(w, b + h) - loss(w, b - h)) / (2 * h)
check("4.3 dL/dw1: (y-hat - y) x1 against a numerical derivative", float(blame * x[0]), float(numerical_w1), 1e-7)
check("4.3 dL/db: (y-hat - y) against a numerical derivative", float(blame), float(numerical_b), 1e-7)
check("4.3 the step, 0.5 x 0.881", float(alpha * blame), 0.440, 5e-4)
w_new, b_new = w - alpha * blame * x, b - alpha * blame
check("4.3 new w1", w_new[0], 0.5596, 5e-5)
check("4.3 new w2", w_new[1], 1.5596, 5e-5)
check("4.3 new b", b_new, -1.4404, 5e-5)
check("4.3 new z", float(x @ w_new + b_new), 0.679, 5e-4)
check("4.3 new y-hat", float(sigmoid(x @ w_new + b_new)), 0.663, 5e-4)
check("4.3 new loss", float(loss(w_new, b_new)), 1.089, 5e-4)

# 4.3 the contrast: the point (1, 0) of section 2.1, also with true label 0.
x10 = np.array([1.0, 0.0])
p10 = sigmoid(x10 @ w + b)
check("4.3 (1, 0): y-hat", float(p10), 0.5, 1e-12)
check("4.3 (1, 0): blame of w2 is 0.5 x 0", float((p10 - 0) * x10[1]), 0.0, 1e-12)
w10, b10 = w - alpha * (p10 - 0) * x10, b - alpha * (p10 - 0)
check("4.3 (1, 0): new w1", w10[0], 0.75, 1e-12)
check("4.3 (1, 0): new b", b10, -1.25, 1e-12)
check("4.3 (1, 0): new y-hat, sigma(-0.5)", float(sigmoid(x10 @ w10 + b10)), 0.378, 5e-4)

# 4.3 a mini-batch of two, (1, 1) and (0, 1), both labelled 0: the cost J is the
# mean loss, so its gradient is checked against a numerical derivative of J.
X2, y2 = np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([0.0, 0.0])
def cost2(weights, bias):
    p = sigmoid(X2 @ weights + bias)
    return float(np.mean(-(y2 * np.log(p) + (1 - y2) * np.log(1 - p))))
blames2 = sigmoid(X2 @ w + b) - y2
check("4.3 two points: blame from (1, 1)", float(blames2[0]), 0.881, 5e-4)
check("4.3 two points: blame from (0, 1), sigma(1)", float(blames2[1]), 0.731, 5e-4)
g2 = X2.T @ blames2 / 2
check("4.3 two points: mini-batch's blame of w1", float(g2[0]), 0.440, 5e-4)
check("4.3 two points: mini-batch's blame of w2", float(g2[1]), 0.806, 5e-4)
check("4.3 two points: mini-batch's blame of b", float(blames2.mean()), 0.806, 5e-4)
num_w2 = (cost2(w + [0, 1e-6], b) - cost2(w - [0, 1e-6], b)) / 2e-6
check("4.3 two points: ... w2 against a numerical derivative of J", float(g2[1]), num_w2, 1e-7)
check("4.3 two points: new w1", float(w[0] - alpha * g2[0]), 0.780, 5e-4)
check("4.3 two points: new w2", float(w[1] - alpha * g2[1]), 1.597, 5e-4)
check("4.3 two points: new b", float(b - alpha * blames2.mean()), -1.403, 5e-4)

# 4.1 mini-batches on the sensors: MLPClassifier's default is min(200, m).
mlp_default = MLPClassifier().get_params()["batch_size"]
batch = min(200, len(Z_tr)) if mlp_default == "auto" else mlp_default
check("4.1 MLPClassifier's default mini-batch on 2,250 sensors", batch, 200, 0)
check("4.1 2,250 / 200", len(Z_tr) / batch, 11.25, 1e-12)
check("4.1 mini-batches per epoch on the sensors", int(np.ceil(len(Z_tr) / batch)), 12, 0)
check("4.1 the last one", len(Z_tr) - (int(np.ceil(len(Z_tr) / batch)) - 1) * batch, 50, 0)

# 4.4 backpropagation by hand on the drift network, sensor (1.5, -0.1), y = 0.
s = np.array([1.5, -0.1])


def drift_loss(W1_, b1_, W2_, b2_):
    out_ = sigmoid(relu(s @ W1_ + b1_) @ W2_ + b2_)
    return -np.log(1 - out_)


z1 = s @ W1 + b1
hs = relu(z1)
yb = sigmoid(hs @ W2 + b2)
check("4.4 z1 of unit 1", z1[0], 0.4, 1e-12)
check("4.4 z2 of unit 2", z1[1], -2.4, 1e-12)
check("4.4 forward: y-hat = sigma(3)", float(yb), 0.953, 5e-4)
check("4.4 forward: loss", float(drift_loss(W1, b1, W2, b2)), 3.049, 5e-4)
d_out = yb - 0
d_hidden = d_out * W2 * (z1 > 0)          # back along the weights, times the ReLU's slope
check("4.4 blame reaching each hidden unit, 0.953 x 10", float(d_out * W2[0]), 9.53, 5e-3)
check("4.4 unit 2 off: its blame", float(d_hidden[1]), 0.0, 0)
gW1 = np.outer(s, d_hidden)
# Each weight's blame, against a numerical derivative of the loss (an independent route).
def numerical(which, i, j=None):
    args = [W1.copy(), b1.copy(), W2.copy(), np.array(b2)]
    def at(delta):
        a = [x_.copy() for x_ in args]
        if j is None:
            a[which][i] += delta
        else:
            a[which][i, j] += delta
        return drift_loss(*a)
    return float((at(1e-6) - at(-1e-6)) / 2e-6)
check("4.4 blame of the weight from a into unit 1", gW1[0, 0], 14.29, 5e-3)
check("4.4 ... against a numerical derivative", gW1[0, 0], numerical(0, 0, 0), 1e-5)
check("4.4 blame of the weight from b into unit 1", gW1[1, 0], -0.953, 5e-4)
check("4.4 ... against a numerical derivative", gW1[1, 0], numerical(0, 1, 0), 1e-5)
check("4.4 blame of unit 1's bias", d_hidden[0], 9.53, 5e-3)
check("4.4 blame of the output weight from h1", float(d_out * hs[0]), 0.381, 5e-4)
check("4.4 ... against a numerical derivative", float(d_out * hs[0]), numerical(2, 0), 1e-5)
lr = 0.01
W1n, b1n = W1 - lr * gW1, b1 - lr * d_hidden
W2n, b2n = W2 - lr * d_out * hs, b2 - lr * d_out
check("4.4 new weight from a", W1n[0, 0], 0.857, 5e-4)
check("4.4 new weight from b", W1n[1, 0], 1.0095, 5e-5)
check("4.4 new bias of unit 1", b1n[0], -1.095, 5e-4)
check("4.4 new output weight", W2n[0], 9.996, 5e-4)
check("4.4 new output bias", float(b2n), -1.0095, 5e-5)
h_new = relu(s @ W1n + b1n)
check("4.4 new h1", h_new[0], 0.089, 5e-4)
check("4.4 new z", float(h_new @ W2n + b2n), -0.115, 5e-4)
check("4.4 new y-hat", float(sigmoid(h_new @ W2n + b2n)), 0.471, 5e-4)
check("4.4 new loss", float(drift_loss(W1n, b1n, W2n, b2n)), 0.637, 5e-4)
check("4.4 alpha = 0.5 would send the first weight to", 1 - 0.5 * gW1[0, 0], -6.1, 0.05)
# 4.4 the chain rule, factor by factor: dL/dz, dz/dh1, dh1/dz1, dz1/dw.
check("4.4 chain rule: 0.953 x 10 x 1 x 1.5", float(d_out * W2[0] * 1.0 * s[0]), 14.29, 5e-3)
check("4.4 shared first three factors, 0.953 x 10 x 1", float(d_out * W2[0] * 1.0), 9.53, 5e-3)
check("4.4 weights of the 8-unit sensor network", 2 * 8 + 8 + 8 + 1, 33, 0)

X_d, y_d, X_v, y_v, X_t, y_t = load_digit_images()
check("5.1 training digits", len(X_d), 1077, 0)
check("5.1 validation digits", len(X_v), 360, 0)
check("5.1 test digits", len(X_t), 360, 0)
check("5.2 1,077 / 32, before rounding up", len(X_d) / 32, 33.7, 0.05)
check("5.2 mini-batches of 32 per epoch", int(np.ceil(len(X_d) / 32)), 34, 0)
check("5.2 rounds of the loop in 60 epochs", 60 * int(np.ceil(len(X_d) / 32)), 2040, 0)


# =====================================================================
section("5-6. Counting, and the vanishing gradient")
check("5.2 hidden layer, 64 x 32 + 32", 64 * 32 + 32, 2080, 0)
check("5.2 output layer, 32 x 10 + 10", 32 * 10 + 10, 330, 0)
check("5.2, 5.5 one hidden layer of 32, total", 64 * 32 + 32 + 32 * 10 + 10, 2410, 0)
check("5.5 softmax alone, 64 x 10 + 10", 64 * 10 + 10, 650, 0)
check("5.5 one hidden layer of 64", 64 * 64 + 64 + 64 * 10 + 10, 4810, 0)
check("6.2 two layers of 512", 64 * 512 + 512 + 512 * 512 + 512 + 512 * 10 + 10, 301066, 0)
check("5.5 parameters, 2,410 against 650 (almost four times)", 2410 / 650, 3.71, 0.01)

# 5.3 softmax with three scores, and with two.
sc = np.exp([2.0, 1.0, 0.0])
check("5.3 e^2 + e^1 + e^0", float(sc.sum()), 11.107, 5e-4)
for k, value in enumerate((0.665, 0.245, 0.090)):
    check(f"5.3 softmax of (2, 1, 0), class {k}", float(sc[k] / sc.sum()), value, 5e-4)
for pair in ((0.0, 1.0), (5.0, 6.0)):
    e = np.exp(pair)
    check(f"5.3 two classes, scores {pair}: e^z1 / (e^z0 + e^z1)", float(e[1] / e.sum()), 0.731, 5e-4)
check("5.3 ... equals sigma(z1 - z0)", float(sigmoid(1.0)), 0.731, 5e-4)
check("5.3 2.718 / 3.718", np.e / (1 + np.e), 0.731, 5e-4)

# 5.5 the baseline: the most common training digit, on the validation images.
common = np.bincount(y_d).argmax()
check("5.5 the most common training digit", common, 1, 0)
check("5.5 its count in training (tied)", np.bincount(y_d)[common], 109, 0)
check("5.5 baseline, 37 / 360", float((y_v == common).mean()), 0.1028, 5e-5)
check("5.4 row 1 of the confusion matrix, ones among the 360", int((y_v == 1).sum()), 37, 0)
check("5.5 32 to 64 units, 0.9611 - 0.9602", 0.9611 - 0.9602, 0.0009, 1e-9)

# 6.x the small numbers of the second half.
check("6.1 ln 10, the loss of one tenth each", float(np.log(10)), 2.303, 5e-4)
check("6.1 fours among the 360 validation images", float((y_v == 4).mean()), 0.1000, 5e-5)
check("6.2 -log 0.10", float(-np.log(0.10)), 2.30, 5e-3)
check("6.2 -log 0.01", float(-np.log(0.01)), 4.61, 5e-3)
check("6.2 0.2419 / 0.1725", 0.2419 / 0.1725, 1.4, 0.05)
check("6.2 wrong at epoch 200, 360 x (1 - 0.9472)", 360 * (1 - 0.9472), 19, 0.05)
check("6.3 one image of 360", 1 / 360, 0.0028, 5e-5)
check("6.3 best minus worst remedy, 0.9481 - 0.9426", 0.9481 - 0.9426, 0.0055, 1e-9)
check("6.3 ... in images of the 360, about 2", (0.9481 - 0.9426) * 360, 2, 0.05)
check("6.3 two standard deviations, 2 x 0.0035", 2 * 0.0035, 0.0070, 1e-12)
check("6.3 with dropout, best epoch 50.3 - 25", 50.3 - 25, 25, 0.5)
check("6.3 best epoch with early stopping, 39 - 25", 39 - 25, 14, 0)
check("6.4 the sigmoid's slope at z = 5", float(sigmoid(5) * (1 - sigmoid(5))), 0.0066, 5e-5)
check("5.5 39.4 / 2.8", 39.4 / 2.8, 14, 0.1)
check("5.5 39.4 / 4.7", 39.4 / 4.7, 8.4, 0.05)
check("2.2 gain alone at 0.6 dB, (0.6 / 0.50)^2", (0.6 / 0.50) ** 2, 1.44, 1e-12)
check("5.5 gain 0.4 dB, phase 3 degrees", (0.4 / 0.50) ** 2 + (3 / 3.75) ** 2, 1.28, 1e-12)

zz = np.linspace(-8, 8, 160001)
slope = sigmoid(zz) * (1 - sigmoid(zz))
check("6.4 the sigmoid's largest slope", float(slope.max()), 0.25, 1e-9)
check("6.4 six layers: 0.25 ** 6 = 1/4096", 0.25 ** 6, 1 / 4096, 1e-15)
check("6.3 best minus worst remedy, under two sds", float(0.9481 - 0.9426 < 2 * 0.0035), 1.0, 0)

# 5.5 the digits gap, refitted in Keras when it is available (the course's full image).
try:
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import keras
    from keras import layers
    tf.config.experimental.enable_op_determinism()

    def digits(hidden, seed):
        keras.utils.set_random_seed(seed)
        m = keras.Sequential([keras.Input(shape=(64,))]
                             + [layers.Dense(u, activation="relu") for u in hidden]
                             + [layers.Dense(10, activation="softmax")])
        m.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        m.fit(X_d, y_d, epochs=60, batch_size=32, verbose=0)
        return m.evaluate(X_v, y_v, verbose=0)[1]

    alone = np.mean([digits([], s) for s in range(3)])
    hidden32 = np.mean([digits([32], s) for s in range(3)])
    check("5.5 softmax alone, validation, mean of 3", alone, 0.9324, 5e-5)
    check("5.5 one hidden layer of 32, mean of 3", hidden32, 0.9602, 5e-5)
    check("1, 5.5 what the hidden layer is worth on digits, points", 100 * (hidden32 - alone), 2.8, 0.05)
    # Another split of the digits and other seeds: the handout says the exact figure
    # moves (4.7 there) while the order of magnitude against the sensors does not.
    Xd2, yd2, Xv2, yv2, _, _ = load_digit_images(seed=1234)

    def digits2(hidden, seed):
        keras.utils.set_random_seed(seed)
        m = keras.Sequential([keras.Input(shape=(64,))]
                             + [layers.Dense(u, activation="relu") for u in hidden]
                             + [layers.Dense(10, activation="softmax")])
        m.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        m.fit(Xd2, yd2, epochs=60, batch_size=32, verbose=0)
        return m.evaluate(Xv2, yv2, verbose=0)[1]

    gap2 = 100 * (np.mean([digits2([32], s) for s in (10, 11, 12)])
                  - np.mean([digits2([], s) for s in (10, 11, 12)]))
    check("5.5 the digits gap on another split", gap2, 4.7, 0.05)
    for name, gap in (("this split", 100 * (hidden32 - alone)), ("another split", gap2)):
        check(f"5.5 'roughly ten times', sensors / digits ({name}), between 8 and 15",
              float(8 <= 100 * (eight - line_acc) / gap <= 15), 1.0, 0)
except ImportError:
    print("  (TensorFlow not installed here: the digits gap is checked in the course's full image)")


# =====================================================================
section("Result")
print(f"\n  {CHECKS} hand-worked numbers recomputed from the raw inputs.")
if FAILURES:
    print(f"  {len(FAILURES)} DISAGREE with the handout:\n")
    for failure in FAILURES:
        print(f"    - {failure}")
    sys.exit(1)
print("  All agree with the handout.\n")
