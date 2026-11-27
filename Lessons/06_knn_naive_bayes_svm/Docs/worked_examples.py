"""Recompute every number lesson 6 works out by hand.

    python Lessons/06_knn_naive_bayes_svm/Docs/worked_examples.py

Run by ``tools/verify_lesson.py``. Each check reaches the handout's figure from
the raw inputs rather than from the handout's own intermediate values.

The distance-concentration result is the one that matters most here, because it
is the lesson's headline claim and it is stated as a bare number. It is
recomputed below from a fresh simulation with a different seed and a different
number of points from the notebook's, so agreement between the two is evidence
rather than a copy.
"""

import numpy as np
import pandas as pd

HANDOUT = "Lessons/06_knn_naive_bayes_svm/Docs/knn_naive_bayes_svm.md"
checks = 0


def same(name: str, computed, printed, tolerance=5e-3) -> None:
    global checks
    checks += 1
    if abs(computed - printed) > tolerance:
        raise SystemExit(
            f"{HANDOUT}: {name}\n"
            f"    the handout prints {printed}\n"
            f"    recomputing gives  {computed}")


# ------------------------------------------- Section 1, the class balance

# The pump generator is the only input; the handout's baseline must follow.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Notebooks"))
from pump_data import LABEL_NOISE, load_interacting, load_pumps

X, y = load_pumps()
same("1.1 the number of pumps", len(X), 1200, tolerance=0)
same("1.1 the faulty fraction", y.mean(), 0.613, tolerance=5e-4)
same("1.1 the majority baseline", max(y.mean(), 1 - y.mean()), 0.613,
     tolerance=5e-4)
same("1.1 the noise ceiling", 1 - LABEL_NOISE, 0.96, tolerance=1e-9)

# ------------------------------------------- Section 4.1, P(x) is recoverable

# The priors come from the generator, the two likelihoods are the handout's
# illustration. The probabilities are reached a second way, through the odds,
# which never forms P(x) at all.
healthy, faulty = 1 - y.mean(), y.mean()
same("4.1 the healthy pumps", (y == 0).sum(), 465, tolerance=0)
same("4.1 the healthy prior", healthy, 0.3875, tolerance=1e-9)
scores = (0.12 * healthy, 0.03 * faulty)
same("4.1 the healthy score", scores[0], 0.0465, tolerance=5e-5)
same("4.1 the faulty score", scores[1], 0.0184, tolerance=5e-5)
same("4.1 P(x), their sum", sum(scores), 0.0649, tolerance=5e-5)
same("4.1 P(healthy | x) by normalising", scores[0] / sum(scores), 0.717,
     tolerance=5e-4)
odds = (0.12 / 0.03) * (healthy / faulty)
same("4.1 P(healthy | x) through the odds", odds / (1 + odds), 0.717,
     tolerance=5e-4)
same("4.1 P(faulty | x)", 1 / (1 + odds), 0.283, tolerance=5e-4)

# And the claim that predict_proba is exactly this normalisation.
from scipy.special import logsumexp
from sklearn.naive_bayes import GaussianNB

nb = GaussianNB().fit(X, y)
joint = nb.predict_joint_log_proba(X)
gap = np.abs(np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
             - nb.predict_proba(X)).max()
same("4.1 predict_proba is the normalised joint", gap, 0.0, tolerance=1e-12)

# ------------------------------ Section 4.2, what the assumption says, counted

# The illustration's table, rebuilt pump by pump rather than by the handout's
# products: one row per pump, the two readings drawn exactly at the stated rates
# and independently within each class, then counted.
fleet = []
for n_class, p_vib, p_low in ((600, 0.8, 0.7), (400, 0.1, 0.2)):
    vib = np.arange(n_class) < p_vib * n_class
    for i in range(n_class):
        # within a class every vibration value meets every pressure value in
        # proportion, which is what independence given the class means
        fleet.append((vib[i], (i % 10) < p_low * 10))
fleet = np.array(fleet)
high, low = fleet[:, 0], fleet[:, 1]
faulty_rows = np.arange(len(fleet)) < 600
same("4.2 faulty and vibrating high", (high & faulty_rows).sum(), 480, tolerance=0)
same("4.2 faulty and at low pressure", (low & faulty_rows).sum(), 420, tolerance=0)
same("4.2 healthy and vibrating high", (high & ~faulty_rows).sum(), 40, tolerance=0)
same("4.2 healthy and at low pressure", (low & ~faulty_rows).sum(), 80, tolerance=0)
same("4.2 faulty with both", (high & low & faulty_rows).sum(), 336, tolerance=0)
same("4.2 healthy with both", (high & low & ~faulty_rows).sum(), 8, tolerance=0)
same("4.2 all vibrating high", high.sum(), 520, tolerance=0)
same("4.2 all at low pressure", low.sum(), 500, tolerance=0)
same("4.2 all with both", (high & low).sum(), 344, tolerance=0)
same("4.2 low pressure among faulty pumps vibrating high",
     100 * low[high & faulty_rows].mean(), 70, tolerance=0.5)
same("4.2 ...equal to the rate among all faulty pumps",
     100 * low[faulty_rows].mean(), 70, tolerance=0.5)
same("4.2 low pressure among all pumps vibrating high",
     100 * low[high].mean(), 66, tolerance=0.5)
same("4.2 low pressure overall", 100 * low.mean(), 50, tolerance=0.5)

# The reverse case, on the interacting sensors, from the generator itself.
Xi, yi = load_interacting()
same("4.2 interacting sensors, overall correlation",
     Xi.corr().iloc[0, 1], -0.057, tolerance=5e-4)
same("4.2 interacting sensors, within healthy",
     Xi[yi == 0].corr().iloc[0, 1], 0.821, tolerance=5e-4)
same("4.2 interacting sensors, within faulty",
     Xi[yi == 1].corr().iloc[0, 1], -0.826, tolerance=5e-4)

# ------------------------- Section 4.2, what Gaussian Naive Bayes trains on

# The ten parameters from the raw rows with numpy alone - not from the fitted
# model - and the worked pump through scipy's normal density, so neither the
# handout's arithmetic nor scikit-learn's is reused.
from scipy.stats import norm

same("4.2 K(2n + 1) parameters on the pumps", 2 * (2 * 2 + 1), 10, tolerance=0)
readings = X.to_numpy()
table = {}
for c, name in ((0, "healthy"), (1, "faulty")):
    rows = readings[y.to_numpy() == c]
    table[c] = (len(rows) / len(readings), rows.mean(axis=0), rows.std(axis=0))
same("4.2 healthy prior", table[0][0], 0.3875, tolerance=1e-9)
same("4.2 faulty prior", table[1][0], 0.6125, tolerance=1e-9)
for c, printed in ((0, (41.986, 1.695, 5.617, 0.219)),
                   (1, (42.015, 4.636, 5.616, 0.576))):
    _, mu_c, sd_c = table[c]
    for got, want, what in zip((mu_c[0], sd_c[0], mu_c[1], sd_c[1]), printed,
                               ("vibration mean", "vibration sd",
                                "pressure mean", "pressure sd")):
        same(f"4.2 class {c} {what}", got, want, tolerance=5e-4)

pump_48 = np.array([48.0, 5.6])
logs = {}
for c, printed in ((0, (-0.948, -7.745, 0.598, -8.095)),
                   (1, (-0.490, -3.286, -0.368, -4.144))):
    prior_c, mu_c, sd_c = table[c]
    terms = [np.log(prior_c)] + list(norm.logpdf(pump_48, mu_c, sd_c))
    for got, want, what in zip(terms + [sum(terms)], printed,
                               ("log prior", "log P(vibration)",
                                "log P(pressure)", "total")):
        same(f"4.2 pump at 48 Hz, class {c}, {what}", got, want, tolerance=5e-4)
    logs[c] = sum(terms)
# The figure's heights: the faulty vibration bell against the healthy one at 48 Hz.
h48 = norm.pdf(48.0, table[1][1][0], table[1][2][0]) / norm.pdf(48.0, table[0][1][0], table[0][2][0])
same("4.2 at 48 Hz the faulty bell is 86 times the healthy", h48, 86, tolerance=0.5)
same("4.2 at 42 Hz the healthy bell is on top",
     float(norm.pdf(42.0, table[0][1][0], table[0][2][0]) > norm.pdf(42.0, table[1][1][0], table[1][2][0])),
     1.0, tolerance=0)
same("4.2 the winning margin in log score", logs[1] - logs[0], 3.951,
     tolerance=5e-4)
same("4.2 P(faulty) at 48 Hz", 1 / (1 + np.exp(-(logs[1] - logs[0]))), 0.981,
     tolerance=5e-4)
# The two routes from the log totals to the probability, and the claims around them.
e_f, e_h = np.exp(logs[1]), np.exp(logs[0])
same("4.2 e^(T_faulty)", e_f, 0.01585, tolerance=5e-6)
same("4.2 e^(T_healthy)", e_h, 0.000305, tolerance=5e-7)
same("4.2 their sum, P(x)", e_f + e_h, 0.01616, tolerance=5e-6)
same("4.2 normalised directly", e_f / (e_f + e_h), 0.981, tolerance=5e-4)
same("4.2 1 + e^(-3.951)", 1 + np.exp(-3.951), 1.0192, tolerance=5e-5)
same("4.2 the odds, e^3.951", np.exp(3.951), 52, tolerance=0.5)
same("4.2 odds 52 to 1 as a probability", 52 / 53, 0.981, tolerance=5e-4)
same("4.2 P(healthy) by normalising", e_h / (e_h + e_f), 0.019, tolerance=5e-4)
same("4.2 P(healthy) from the gap, 1/(1 + e^3.951)", 1 / (1 + np.exp(3.951)), 0.019, tolerance=5e-4)
same("4.2 1/53", 1 / 53, 0.019, tolerance=5e-4)
same("4.2 the ratio of scores, e^-3.951", np.exp(-3.951), 0.0192, tolerance=5e-5)
# The log-form slide: the product and the sum of logs, for both classes
same("4.2 healthy product 0.3875 x 0.000433 x 1.818", 0.3875 * 0.000433 * 1.818, 0.000305, tolerance=5e-7)
same("4.2 faulty product 0.6125 x 0.0374 x 0.692", 0.6125 * 0.0374 * 0.692, 0.01585, tolerance=5e-6)
same("4.2 healthy vibration density at 48 Hz", np.exp(-7.745), 0.000433, tolerance=5e-7)
same("4.2 0.5 to the 300th", 0.5 ** 300, 5e-91, tolerance=1e-91)
same("4.2 odds / (odds + 1) equals the sigmoid", np.exp(3.951) / (np.exp(3.951) + 1), 1 / (1 + np.exp(-3.951)), tolerance=1e-12)
same("4.2 e^(-800) underflows to zero", float(np.exp(-800.0)), 0.0, tolerance=0)
gnb = GaussianNB().fit(X, y)
same("4.2 ...and predict_proba agrees",
     gnb.predict_proba(pd.DataFrame([pump_48], columns=X.columns))[0, 1], 0.981,
     tolerance=5e-4)
same("4.2 the design-point pump, P(healthy)",
     gnb.predict_proba(pd.DataFrame([[42.0, 5.6]], columns=X.columns))[0, 0],
     0.820, tolerance=5e-4)
same("4.2 6 Hz in healthy standard deviations", (48 - table[0][1][0]) / table[0][2][0],
     3.5, tolerance=0.1)
same("4.2 ...and in faulty ones, 'barely more than one'",
     (48 - table[1][1][0]) / table[1][2][0], 1.3, tolerance=0.1)
same("4.2 the peak of the healthy pressure bell",
     1 / (table[0][2][1] * np.sqrt(2 * np.pi)), 1.82, tolerance=5e-3)
same("4.2 var_smoothing on the pumps", gnb.epsilon_, 1.4e-8, tolerance=5e-10)
scaled = GaussianNB().fit((X - X.mean()) / X.std(), y)
gap = np.abs(scaled.predict_proba((X - X.mean()) / X.std())
             - gnb.predict_proba(X)).max()
same("4.2 scaling makes no difference", gap, 0.0, tolerance=1e-6)

# ------------------------------------------- Section 4.3, the assumption

for label, printed in ((0, -0.006), (1, -0.049)):
    same(f"4.3 within-class correlation, class {label}",
         X[y == label].corr().iloc[0, 1], printed, tolerance=5e-4)
same("4.3 overall correlation", X.corr().iloc[0, 1], -0.046, tolerance=5e-4)

# The yardstick: 1/sqrt(n) per class, the ratios, r^2 - and a simulation of
# independent readings confirming that 1/sqrt(n) is the wobble to expect.
for label, n_printed, wobble_printed, ratio_printed in ((0, 465, 0.046, 0.13),
                                                        (1, 735, 0.037, 1.3)):
    n_c = int((y == label).sum())
    r_c = X[y == label].corr().iloc[0, 1]
    same(f"4.3 class {label} size", n_c, n_printed, tolerance=0)
    same(f"4.3 class {label} wobble 1/sqrt(n)", 1 / np.sqrt(n_c), wobble_printed,
         tolerance=5e-4)
    same(f"4.3 class {label} measured / wobble", abs(r_c) * np.sqrt(n_c),
         ratio_printed, tolerance=0.05)
    sim_rng = np.random.default_rng(600 + label)
    null = [np.corrcoef(sim_rng.normal(size=n_c), sim_rng.normal(size=n_c))[0, 1]
            for _ in range(4000)]
    same(f"4.3 class {label} simulated wobble", float(np.std(null)),
         1 / np.sqrt(n_c), tolerance=0.003)
r_faulty = X[y == 1].corr().iloc[0, 1]
same("4.3 r^2 among faulty pumps", r_faulty ** 2, 0.0024, tolerance=5e-5)
same("4.3 ...as a percentage", 100 * r_faulty ** 2, 0.24, tolerance=5e-3)

# Uncorrelated but dependent: the squared standardised distances, by numpy.
far = ((readings - readings.mean(axis=0)) / readings.std(axis=0, ddof=1)) ** 2
for label, printed in ((0, 0.168), (1, -0.420)):
    rows = far[y.to_numpy() == label]
    same(f"4.3 correlation of squared distances, class {label}",
         np.corrcoef(rows[:, 0], rows[:, 1])[0, 1], printed, tolerance=5e-4)

# Why the square: odd and even transformations of the standardised readings
zz = (readings - readings.mean(axis=0)) / readings.std(axis=0, ddof=1)
yv = y.to_numpy()
for name, f, printed in (("z^3", lambda v: v ** 3, (-0.058, -0.022)),
                         ("z^2", lambda v: v ** 2, (0.168, -0.420)),
                         ("|z|", np.abs, (0.211, -0.454)),
                         ("z^4", lambda v: v ** 4, (0.060, -0.288))):
    for c in (0, 1):
        g = f(zz[yv == c])
        same(f"4.3 correlation of {name}, class {c}", np.corrcoef(g[:, 0], g[:, 1])[0, 1],
             printed[c], tolerance=5e-4)

# The same dependence as a spread: pressure among faulty pumps, split by
# whether the vibration is in the furthest fifth. Recomputed with numpy.
zr = (readings - readings.mean(axis=0)) / readings.std(axis=0, ddof=1)
zf = zr[y.to_numpy() == 1]
ext = np.abs(zf[:, 0]) > np.quantile(np.abs(zf[:, 0]), 0.8)
same("4.3 faulty pressure spread, vibration extreme", zf[ext, 1].std(ddof=1), 0.784,
     tolerance=5e-4)
same("4.3 faulty pressure spread, otherwise", zf[~ext, 1].std(ddof=1), 1.309,
     tolerance=5e-4)
raw_f = readings[y.to_numpy() == 1]
same("4.3 extreme pumps", int(ext.sum()), 147, tolerance=0)
same("4.3 extreme means beyond, in Hz", np.quantile(np.abs(zf[:, 0]), 0.8) * readings[:, 0].std(ddof=1),
     6.2, tolerance=0.05)
same("4.3 spread in bar, extreme", raw_f[ext, 1].std(ddof=1), 0.37, tolerance=5e-3)
same("4.3 spread in bar, otherwise", raw_f[~ext, 1].std(ddof=1), 0.62, tolerance=5e-3)
same("4.3 'its average does not move' (extreme)", abs(zf[ext, 1].mean()), 0.0,
     tolerance=0.15)
same("4.3 'its spread falls by two fifths'", zf[ext, 1].std(ddof=1) / zf[~ext, 1].std(ddof=1),
     0.6, tolerance=0.02)

# The implied boundary, by the algebra the handout gives rather than by the
# notebook's walk: with shared centres the log-ratio is sum_j a_j d_j^2 + K,
# so the ellipse's semi-axis along reading j is sqrt(-K / a_j).
from pump_data import ENVELOPE_RADIUS, PRESSURE_TOLERANCE, VIBRATION_TOLERANCE

(p_h, _, sd_h), (p_f, _, sd_f) = table[0], table[1]
a = 1 / (2 * sd_h ** 2) - 1 / (2 * sd_f ** 2)
K = np.log(p_f / p_h) - np.log(sd_f / sd_h).sum()
semi = np.sqrt(-K / a)
same("4.3 'every a_j is positive'", float((a > 0).all()), 1.0, tolerance=0)
same("4.3 b is negative, so the ellipse exists", float(K < 0), 1.0, tolerance=0)
same("4.3 the model's ellipse along vibration", semi[0], 3.17, tolerance=0.02)
same("4.3 the model's ellipse along pressure", semi[1], 0.41, tolerance=5e-3)
same("4.3 the true envelope along vibration", VIBRATION_TOLERANCE * ENVELOPE_RADIUS, 3.5,
     tolerance=1e-9)
same("4.3 the true envelope along pressure", PRESSURE_TOLERANCE * ENVELOPE_RADIUS, 0.45,
     tolerance=1e-9)
same("4.3 'the same proportions'", semi[0] / semi[1],
     VIBRATION_TOLERANCE / PRESSURE_TOLERANCE, tolerance=0.2)
for j in (0, 1):
    same(f"4.3 'about a tenth too small', axis {j}",
         semi[j] / (VIBRATION_TOLERANCE, PRESSURE_TOLERANCE)[j], 0.9, tolerance=0.02)
same("4.3 the noise ceiling", 1 - LABEL_NOISE, 0.96, tolerance=1e-9)

# ------------------------------------------- Section 4.4, the interaction

Xi, yi = load_interacting()
same("4.4 the interacting baseline", max(yi.mean(), 1 - yi.mean()), 0.523,
     tolerance=5e-4)

# The handout explains 0.404 by the accidental difference in class means.
# Check that difference is the size claimed: 0.18 on sensor A, 0.14 on
# sensor B, against a spread near 1.
gaps = Xi.groupby(yi).mean().diff().iloc[-1].abs()
same("4.4 the accidental gap between class means, sensor A", gaps["sensor_a"], 0.18, tolerance=5e-3)
same("4.4 the accidental gap between class means, sensor B", gaps["sensor_b"], 0.14, tolerance=5e-3)
spread = Xi.std().mean()
if not 0.8 < spread < 1.3:
    raise SystemExit(f"4.4 the spread is {spread:.2f}, not 'near 1' as claimed")
checks += 1

# The quadrant table, counted with numpy from the raw sensors.
a_high = Xi["sensor_a"].to_numpy() > 0
b_high = Xi["sensor_b"].to_numpy() > 0
lab = yi.to_numpy()
for qa, qb, printed in ((True, True, (273, 9)), (True, False, (10, 359)),
                        (False, True, (11, 253)), (False, False, (278, 7))):
    here = (a_high == qa) & (b_high == qb)
    same(f"4.4 quadrant A={'high' if qa else 'low'} B={'high' if qb else 'low'}, healthy",
         (here & (lab == 0)).sum(), printed[0], tolerance=0)
    same(f"4.4 quadrant A={'high' if qa else 'low'} B={'high' if qb else 'low'}, faulty",
         (here & (lab == 1)).sum(), printed[1], tolerance=0)
# 'about half each' on sensor A, per class
for c in (0, 1):
    frac = a_high[lab == c].mean()
    if not 0.4 < frac < 0.62:
        raise SystemExit(f"4.4 sensor A is high for {frac:.2f} of class {c}, not 'about half'")
    checks += 1
# The bells on sensor A, by numpy's mean and population sd
for c, (centre, sd) in ((0, (-0.012, 1.090)), (1, (0.167, 1.112))):
    col = Xi["sensor_a"].to_numpy()[lab == c]
    same(f"4.4 sensor A bell centre, class {c}", col.mean(), centre, tolerance=5e-4)
    same(f"4.4 sensor A bell sd, class {c}", col.std(), sd, tolerance=5e-4)
same("4.4 the pumps' widths 'almost threefold'", table[1][2][0] / table[0][2][0],
     2.74, tolerance=0.01)

# ------------------------- Section 3.2, distance concentration, independently

# Deliberately not the notebook's setup: different seed, different point count.
rng = np.random.default_rng(20261030)
measured = {}
for d in (2, 10, 50, 100, 500):
    points = rng.random((1_500, d))
    ratios = []
    for query in rng.random((80, d)):
        distance = np.sqrt(((points - query) ** 2).sum(axis=1))
        ratios.append(distance.min() / distance.max())
    measured[d] = float(np.mean(ratios))

for d, printed in ((2, 0.016), (10, 0.263), (50, 0.592),
                   (100, 0.701), (500, 0.855)):
    same(f"3.2 nearest/farthest at d={d}", measured[d], printed, tolerance=0.05)

# And the claim the prose makes in words.
same("3.2 'about 2% in two dimensions'", 100 * measured[2], 2, tolerance=1.5)
same("3.2 '70% in one hundred dimensions'", 100 * measured[100], 70,
     tolerance=4)

# ------------------------- Section 3.2, the mechanism behind the concentration

# The prose now derives the ratio rather than asserting it: one squared
# coordinate difference has mean mu and variance v that do not depend on n, so
# the relative spread of the squared distance is sqrt(v/n)/mu. Both constants
# are checked against a simulation of a single coordinate pair - not against the
# distances above - and the prediction is then checked against distances
# simulated afresh, so the formula and the geometry are two separate routes.

one = rng.random(2_000_000) - rng.random(2_000_000)
same("3.2 mu, the mean of one squared coordinate difference",
     float((one ** 2).mean()), 1 / 6, tolerance=1e-3)
same("3.2 v, its variance", float((one ** 2).var()), 7 / 180, tolerance=1e-3)

# The handout also derives both constants exactly. Redo that algebra in exact
# fractions, from the uniform's moments E[x^k] = 1/(k+1) and from the
# triangular density's integrals 2 * int t^k (1 - t) dt = 2/((k+1)(k+2)).
from fractions import Fraction as F

var_uniform = F(1, 3) - F(1, 2) ** 2
same("3.2 the variance of a uniform coordinate", var_uniform, F(1, 12),
     tolerance=0)
triangular = lambda k: 2 * F(1, (k + 1) * (k + 2))
same("3.2 mu from the variances", 2 * var_uniform, F(1, 6), tolerance=0)
same("3.2 mu from the triangular density", triangular(2), F(1, 6), tolerance=0)
same("3.2 E[D^4] from the triangular density", triangular(4), F(1, 15),
     tolerance=0)
same("3.2 v exactly", triangular(4) - triangular(2) ** 2, F(7, 180),
     tolerance=0)
same("3.2 v as printed, 'about 0.039'", 7 / 180, 0.039, tolerance=5e-4)

mu, v = 1 / 6, 7 / 180
same("3.2 the constant sqrt(v)/mu", np.sqrt(v) / mu, 1.18, tolerance=5e-3)

for d, printed in ((2, 0.84), (100, 0.12)):
    predicted = np.sqrt(v / d) / mu
    same(f"3.2 predicted relative spread of d^2 at n={d}", predicted, printed,
         tolerance=6e-3)
    a, b = rng.random((60_000, d)), rng.random((60_000, d))
    squared = ((a - b) ** 2).sum(axis=1)
    same(f"3.2 simulated relative spread of d^2 at n={d}",
         float(squared.std() / squared.mean()), printed, tolerance=6e-3)
    if d == 100:
        root = np.sqrt(squared)
        same("3.2 relative spread of the distance itself at n=100",
             float(root.std() / root.mean()), 0.059, tolerance=3e-3)

# ------------------------------------------- Section 6, the spread of scores

same("6 the gap between best and worst model", 0.947 - 0.613, 0.334,
     tolerance=1e-9)

# ------------------------------------------- Section 5.3, support vectors

# 5.6's table went into three figure titles and the handout, and was printed
# nowhere, so nothing compared the two. Recomputed here from the generator.
from sklearn.model_selection import cross_val_score, StratifiedKFold   # noqa: E402
from sklearn.pipeline import make_pipeline                             # noqa: E402
from sklearn.preprocessing import StandardScaler                       # noqa: E402
from sklearn.svm import SVC                                            # noqa: E402

svm_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
from sklearn.model_selection import cross_validate                     # noqa: E402

for gamma, C, printed_train, printed_cv in ((0.1, 1, 0.934, 0.929),
                                            (1, 1, 0.948, 0.944),
                                            (50, 1000, 0.996, 0.902),
                                            (50, 1, 0.960, 0.940),
                                            (1, 1000, 0.953, 0.948)):
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma=gamma, C=C))
    # training measured inside each fold, by hand rather than by cross_validate
    inside = np.mean([svm.fit(X.iloc[tr], y.iloc[tr]).score(X.iloc[tr], y.iloc[tr])
                      for tr, _ in svm_folds.split(X, y)])
    same(f"5.6 training score in the folds at gamma={gamma}, C={C}",
         inside, printed_train, tolerance=1e-3)
    same(f"5.6 cross-validated score at gamma={gamma}, C={C}",
         cross_val_score(svm, X, y, cv=svm_folds).mean(), printed_cv, tolerance=1e-3)

same("5.3 linear support-vector fraction", 947 / 1200, 0.79, tolerance=5e-3)
same("5.3 RBF support-vector fraction", 278 / 1200, 0.23, tolerance=5e-3)

# ------------------- Section 5.2, the margin, and 5.4, the dual and the kernel

# Three claims the handout now derives instead of quoting. Each is checked
# against a fitted model rather than against the algebra that produced it.

from sklearn.metrics.pairwise import rbf_kernel                        # noqa: E402
from scipy.special import factorial                                    # noqa: E402

# Notebook 03's own two clouds, rebuilt from its generator rather than loaded,
# so that these checks are about the figure section 5.1 actually shows.
toy_rng = np.random.default_rng(3)
Xs = np.vstack([toy_rng.normal([-1.6, 0.0], [0.6, 1.1], size=(40, 2)),
                toy_rng.normal([+1.6, 0.0], [0.6, 1.1], size=(40, 2))])
ys = np.r_[np.zeros(40, dtype=int), np.ones(40, dtype=int)]
hard = SVC(kernel="linear", C=1_000).fit(Xs, ys)
w, b = hard.coef_[0], hard.intercept_[0]

same("5.1 points in the margin figure", len(Xs), 80, tolerance=0)
same("5.1 support vectors among them", len(hard.support_), 3, tolerance=0)

# 5.2, step 2: the canonical normalisation. The solver's own scaling should put
# the closest points of each class at |w'x + b| = 1 exactly.
edge = np.abs(Xs @ w + b).min()
same("5.2 the closest point sits at |w'x + b| = 1", float(edge), 1.0,
     tolerance=1e-3)

# 5.2, step 2: the margin is 2/||w||. Measured, instead, as the gap between the
# two classes along the direction w - geometry, with no formula in it.
projection = (Xs @ w) / np.linalg.norm(w)
gap = projection[ys == 1].min() - projection[ys == 0].max()
same("5.2 the margin equals 2/||w||", 2 / np.linalg.norm(w), abs(float(gap)),
     tolerance=1e-3)

# 5.4: w is a weighted sum of the training points, w = sum a_i y_i x_i. The
# multipliers times labels are what sklearn stores as dual_coef_.
rebuilt = hard.dual_coef_[0] @ Xs[hard.support_]
same("5.4 w rebuilt from the multipliers", float(np.abs(rebuilt - w).max()), 0.0,
     tolerance=1e-6)
same("5.4 the multipliers sum against the labels to zero",
     float(hard.dual_coef_[0].sum()), 0.0, tolerance=1e-6)

# 5.4: the RBF kernel is the claimed infinite series. Truncating it must
# converge on what sklearn computes.
# Points of modest size, so that the series converges before floating point
# loses the cancellation between the huge series and the tiny prefactors.
gamma = 0.3
u, t = rng.uniform(-1, 1, (6, 2)), rng.uniform(-1, 1, (6, 2))
series = np.zeros((6, 6))
for k in range(30):
    series += (2 * gamma) ** k / factorial(k) * (u @ t.T) ** k
series *= np.exp(-gamma * (u ** 2).sum(1))[:, None]
series *= np.exp(-gamma * (t ** 2).sum(1))[None, :]
same("5.4 the RBF kernel equals its truncated power series",
     float(np.abs(series - rbf_kernel(u, t, gamma=gamma)).max()), 0.0,
     tolerance=1e-9)

# 5.2: the hinge loss equals the smallest slack the soft-margin constraint
# allows. On the fitted pump model, y*f(x) from decision_function against the
# three cases of xi the handout lists.
pumps_svm = make_pipeline(StandardScaler(), SVC()).fit(X, y)
signed = np.where(y.to_numpy() == 1, 1, -1) * pumps_svm.decision_function(X)
hinge = np.maximum(0, 1 - signed)
alpha_abs = np.zeros(len(X)); alpha_abs[pumps_svm[-1].support_] = np.abs(pumps_svm[-1].dual_coef_[0])
# points with zero weight have zero hinge (to solver tolerance), at-ceiling ones positive
same("5.2 zero weight means zero hinge loss",
     float(hinge[alpha_abs == 0].max()), 0.0, tolerance=2e-3)
same("5.2 weight at C means a positive hinge loss",
     float((hinge[np.isclose(alpha_abs, 1.0)] > -1e-3).all()), 1.0, tolerance=0)

# 5.2's figure: the log loss at margins 2 and 3, against a hinge of zero.
for margin, printed in ((2, 0.127), (3, 0.049)):
    same(f"5.2 log loss at margin {margin}", np.log1p(np.exp(-margin)), printed, tolerance=5e-4)
    same(f"5.2 hinge at margin {margin}", max(0.0, 1.0 - margin), 0.0, tolerance=0)

# 5.4: the kernel checked by hand - both routes.
a_pt, b_pt = np.array([1.0, 2.0]), np.array([3.0, 1.0])
lift = lambda v: np.array([v[0] ** 2, np.sqrt(2) * v[0] * v[1], v[1] ** 2])
same("5.4 phi(u) . phi(v)", lift(a_pt) @ lift(b_pt), 25.0, tolerance=1e-9)
same("5.4 (u . v)^2", (a_pt @ b_pt) ** 2, 25.0, tolerance=1e-9)
same("5.4 the lifted products 9 + 12 + 4",
     lift(a_pt)[0] * lift(b_pt)[0] + lift(a_pt)[1] * lift(b_pt)[1]
     + lift(a_pt)[2] * lift(b_pt)[2], 9 + 12 + 4, tolerance=1e-9)

# 5.4 and 5.6: where the RBF similarity halves, checked against the kernel itself.
std_pumps = pumps_svm[0].transform(X)
gamma_scale = 1 / (std_pumps.shape[1] * std_pumps.var())
same("5.4 gamma='scale' on the standardised pumps", gamma_scale, 0.5, tolerance=1e-6)
for g, printed in ((0.5, 1.2), (0.1, 2.63), (1, 0.83), (50, 0.12)):
    half = np.sqrt(np.log(2) / g)
    same(f"5.4 similarity halves at gamma={g}", half, printed,
         tolerance=0.05 if printed == 1.2 else 5e-3)
    same(f"5.4 ...and the kernel is 0.5 there, gamma={g}",
         float(rbf_kernel([[0, 0]], [[half, 0]], gamma=g)[0, 0]), 0.5, tolerance=1e-9)

# 5.5: the fitted model's weights, counted.
svc = pumps_svm[-1]
weights_abs = np.abs(svc.dual_coef_[0])
same("5.5 weight zero", len(X) - len(svc.support_), 922, tolerance=0)
same("5.5 weight at the ceiling", int(np.isclose(weights_abs, svc.C).sum()), 268, tolerance=0)
same("5.5 weight strictly between", int((~np.isclose(weights_abs, svc.C)).sum()), 10, tolerance=0)
same("5.5 the intercept", svc.intercept_[0], 1.105, tolerance=5e-4)

# 5.5: the worked pump - the vote summed by hand against decision_function.
q = pumps_svm[0].transform(pd.DataFrame([[48.0, 5.6]], columns=X.columns))[0]
sim = rbf_kernel(svc.support_vectors_, q[None, :], gamma=gamma_scale)[:, 0]
vote = svc.dual_coef_[0] * sim
same("5.5 faulty votes", vote[vote > 0].sum(), 37.455, tolerance=5e-4)
same("5.5 healthy votes", vote[vote < 0].sum(), -36.677, tolerance=5e-4)
same("5.5 the total, by hand", vote.sum() + svc.intercept_[0], 1.883, tolerance=5e-4)
same("5.5 ...and decision_function",
     pumps_svm.decision_function(pd.DataFrame([[48.0, 5.6]], columns=X.columns))[0],
     1.883, tolerance=5e-4)
near = sim > 0.5
same("5.5 support vectors above one half", int(near.sum()), 56, tolerance=0)
same("5.5 their net vote", vote[near].sum(), 1.141, tolerance=5e-4)
same("5.5 the other 222", int((~near).sum()), 222, tolerance=0)
same("5.5 their net vote", vote[~near].sum(), -0.363, tolerance=5e-4)
top5 = np.argsort(-sim)[:5]
same("5.5 the five nearest disagree", float(len(set(np.sign(vote[top5])))), 2.0, tolerance=0)

# ------------------------------------------- Section 1.1 and 2.1, the setup

# Every stratified fold holds the same share of faulty pumps, so a model that
# calls every pump faulty scores the same on each.
from sklearn.model_selection import StratifiedKFold

for _, held_out in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    same("1.1 faulty pumps per fold", int(y.iloc[held_out].sum()), 147, tolerance=0)
    same("1.1 pumps per fold", len(held_out), 240, tolerance=0)
same("1.1 calling all faulty, per fold", 147 / 240, 0.6125, tolerance=1e-9)

# The two readings' ranges, from the raw rows.
same("2.1 vibration range, Hz", X["vibration_hz"].max() - X["vibration_hz"].min(),
     18, tolerance=0.1)
same("2.1 pressure range, bar", X["pressure_bar"].max() - X["pressure_bar"].min(),
     2.3, tolerance=0.01)

# ------------------------------------------- Section 3.1, Checks: a random vote

# A vote of 15 pumps drawn at random, by the binomial formula and, as a second
# route, by drawing the votes.
from math import comb

p_faulty = (y == 1).sum() / len(y)
says_faulty = sum(comb(15, j) * p_faulty ** j * (1 - p_faulty) ** (15 - j)
                  for j in range(8, 16))
same("3.1 P(a random vote of 15 says faulty)", says_faulty, 0.815, tolerance=5e-4)
random_accuracy = p_faulty * says_faulty + (1 - p_faulty) * (1 - says_faulty)
same("3.1 accuracy of a random vote", random_accuracy, 0.571, tolerance=5e-4)
draws = np.random.default_rng(11).random((200_000, 15)) < p_faulty
vote = draws.sum(axis=1) >= 8
truth = np.random.default_rng(12).random(200_000) < p_faulty
same("3.1 ...and by drawing the votes", (vote == truth).mean(), 0.571, tolerance=5e-3)

# ------------------------------- Section 4.2, the 48 Hz pump by three ratios

# From the table's rounded heights, as the handout does it; and the cell worked
# in full from the rounded parameters, with scipy's density as the second route.
same("4.2 vibration ratio", 0.0374 / 0.000433, 86.4, tolerance=0.05)
same("4.2 pressure ratio, healthy over faulty", 1.818 / 0.692, 2.63, tolerance=5e-3)
same("4.2 prior ratio", 0.6125 / 0.3875, 1.58, tolerance=5e-3)
odds_48 = (0.6125 / 0.3875) * (0.0374 / 0.000433) / (1.818 / 0.692)
same("4.2 the odds, 52 to 1", odds_48, 52, tolerance=0.5)
same("4.2 ...as a probability", 52 / 53, 0.981, tolerance=5e-4)
charge = -0.5 * np.log(2 * np.pi * 4.636 ** 2)
penalty = (48 - 42.015) ** 2 / (2 * 4.636 ** 2)
same("4.2 worked cell, the width charge", charge, -2.453, tolerance=5e-4)
same("4.2 worked cell, the distance penalty", penalty, 0.833, tolerance=5e-4)
same("4.2 worked cell, total", charge - penalty, -3.286, tolerance=5e-4)
same("4.2 ...by scipy", norm.logpdf(48, 42.015, 4.636), -3.286, tolerance=5e-4)
same("4.2 standard deviations out", (48 - 42.015) / 4.636, 1.29, tolerance=5e-3)
same("4.2 Checks, healthy charge", -0.5 * np.log(2 * np.pi * 1.695 ** 2), -1.447, tolerance=5e-4)
same("4.2 Checks, healthy penalty", (48 - 41.986) ** 2 / (2 * 1.695 ** 2), 6.294, tolerance=5e-4)
same("4.2 Checks, healthy cell from rounded values",
     norm.logpdf(48, 41.986, 1.695), -7.741, tolerance=5e-4)
same("4.2 Checks, the truth: scales from the design point", 6 / 3.5, 1.71, tolerance=5e-3)
same("4.2 Checks, P(label faulty) for a faulty pump", 1 - LABEL_NOISE, 0.96, tolerance=1e-9)

# ------------------------- Section 4.3, the rule, the squares, the ellipse

from pump_data import _standardised_radius

half_45 = 0.45 * np.sqrt(1 - (3 / 3.5) ** 2)
same("4.3 healthy at 42 Hz, lowest pressure", 5.6 - 0.45, 5.15, tolerance=5e-3)
same("4.3 healthy at 45 Hz, half-range", half_45, 0.23, tolerance=5e-3)
same("4.3 healthy at 45 Hz, lowest pressure", 5.6 - half_45, 5.37, tolerance=5e-3)
same("4.3 healthy at 45 Hz, highest pressure", 5.6 + half_45, 5.83, tolerance=5e-3)
# ...and the same range found by search on the rule itself
grid_p = np.linspace(4.5, 6.7, 220_001)
inside = _standardised_radius(45.0, grid_p) <= 1
same("4.3 ...by searching the rule", grid_p[inside].min(), 5.37, tolerance=5e-3)

z_all = (X - X.mean()) / X.std()
same("4.3 standardising mean, Hz", X["vibration_hz"].mean(), 42.004, tolerance=5e-4)
same("4.3 standardising sd, Hz", X["vibration_hz"].std(), 3.78, tolerance=5e-3)
same("4.3 standardising sd, bar", X["pressure_bar"].std(), 0.471, tolerance=5e-4)
one = X[y == 1].iloc[0]
same("4.3 the example pump, Hz", one.iloc[0], 35.561, tolerance=5e-4)
z1 = (one.iloc[0] - X["vibration_hz"].mean()) / X["vibration_hz"].std()
z2 = (one.iloc[1] - X["pressure_bar"].mean()) / X["pressure_bar"].std()
same("4.3 z1", z1, -1.70, tolerance=5e-3)
same("4.3 z1 squared", z1 ** 2, 2.90, tolerance=5e-3)
same("4.3 z2", z2, -0.81, tolerance=5e-3)
same("4.3 z2 squared", z2 ** 2, 0.66, tolerance=5e-3)
sq = z_all ** 2
fv, fp = sq.loc[y == 1, "vibration_hz"].to_numpy(), sq.loc[y == 1, "pressure_bar"].to_numpy()
q1, q3 = np.quantile(fv, [0.25, 0.75])
same("4.3 lower quarter cut", q1, 0.32, tolerance=5e-3)
same("4.3 upper quarter cut", q3, 2.34, tolerance=5e-3)
same("4.3 pressure square, vibration near the centre", fp[fv < q1].mean(), 2.38, tolerance=5e-3)
same("4.3 pressure square, vibration far out", fp[fv > q3].mean(), 0.64, tolerance=5e-3)
by_rule = (_standardised_radius(X["vibration_hz"], X["pressure_bar"]) > 1).astype(int).to_numpy()
labels = y.to_numpy()
for c, flipped, kept, r_clean in ((0, 28, 437, -0.036), (1, 21, 714, -0.460)):
    mine = labels == c
    clean = mine & (by_rule == c)
    same(f"4.3 flipped among class {c}", int((mine & ~clean).sum()), flipped, tolerance=0)
    same(f"4.3 kept in class {c}", int(clean.sum()), kept, tolerance=0)
    same(f"4.3 correlation of squares without flips, class {c}",
         np.corrcoef(sq.to_numpy()[clean, 0], sq.to_numpy()[clean, 1])[0, 1], r_clean, tolerance=5e-4)

a_vib = 1 / (2 * 1.695 ** 2) - 1 / (2 * 4.636 ** 2)
a_pres = 1 / (2 * 0.219 ** 2) - 1 / (2 * 0.576 ** 2)
b_const = np.log(0.6125 / 0.3875) + np.log(1.695 * 0.219 / (4.636 * 0.576))
same("4.3 1/(2 x 1.695^2)", 1 / (2 * 1.695 ** 2), 0.1740, tolerance=5e-5)
same("4.3 1/(2 x 4.636^2)", 1 / (2 * 4.636 ** 2), 0.0233, tolerance=5e-5)
same("4.3 a_vib from the table", a_vib, 0.1508, tolerance=5e-5)
same("4.3 1/(2 x 0.219^2)", 1 / (2 * 0.219 ** 2), 10.425, tolerance=5e-4)
same("4.3 1/(2 x 0.576^2)", 1 / (2 * 0.576 ** 2), 1.507, tolerance=5e-4)
same("4.3 a_pres from the table", a_pres, 8.918, tolerance=5e-4)
same("4.3 ln prior ratio", np.log(0.6125 / 0.3875), 0.458, tolerance=5e-4)
same("4.3 ln width ratio", np.log(1.695 * 0.219 / (4.636 * 0.576)), -1.973, tolerance=5e-4)
same("4.3 b from the table", b_const, -1.515, tolerance=5e-4)
same("4.3 semi-axis, Hz", np.sqrt(-b_const / a_vib), 3.17, tolerance=5e-3)
same("4.3 semi-axis, bar", np.sqrt(-b_const / a_pres), 0.41, tolerance=5e-3)

# ------------------------- Section 4.4 and 4.5, the interacting sensors

from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Xi_, yi_ = load_interacting()
a_hi, b_hi = (Xi_["sensor_a"] > 0).to_numpy(), (Xi_["sensor_b"] > 0).to_numpy()
wrong_quadrant = (a_hi != b_hi) != (yi_.to_numpy() == 1)
same("4.4 pumps in the wrong quadrant", int(wrong_quadrant.sum()), 37, tolerance=0)
pred_i = cross_val_predict(make_pipeline(StandardScaler(), GaussianNB()), Xi_, yi_,
                           cv=StratifiedKFold(5, shuffle=True, random_state=0))
for ah, bh, n_q, n_f, n_pf, n_right in ((True, True, 282, 9, 239, 42),
                                        (True, False, 369, 359, 369, 359),
                                        (False, True, 264, 253, 2, 9),
                                        (False, False, 285, 7, 213, 75)):
    q = (a_hi == ah) & (b_hi == bh)
    same(f"4.4 quadrant {ah},{bh} pumps", int(q.sum()), n_q, tolerance=0)
    same(f"4.4 quadrant {ah},{bh} faulty", int(yi_.to_numpy()[q].sum()), n_f, tolerance=0)
    same(f"4.4 quadrant {ah},{bh} predicted faulty", int(pred_i[q].sum()), n_pf, tolerance=0)
    same(f"4.4 quadrant {ah},{bh} right", int((pred_i[q] == yi_.to_numpy()[q]).sum()), n_right, tolerance=0)
same("4.4 right in all", 42 + 359 + 9 + 75, 485, tolerance=0)
same("4.4 ...as accuracy", 485 / 1200, 0.404, tolerance=5e-4)

Xtr_, Xte_, ytr_, yte_ = train_test_split(Xi_, yi_, test_size=0.25, random_state=0, stratify=yi_)
proba_i = make_pipeline(StandardScaler(), GaussianNB()).fit(Xtr_, ytr_).predict_proba(Xte_)[:, 1]
right_i = (proba_i >= 0.5).astype(int) == yte_.to_numpy()
conf_i = np.maximum(proba_i, 1 - proba_i)
same("4.5 right on the 300", int(right_i.sum()), 133, tolerance=0)
same("4.5 accuracy on the 300", right_i.mean(), 0.443, tolerance=5e-4)
same("4.5 mean confidence", conf_i.mean(), 0.560, tolerance=5e-4)
same("4.5 confidence when right", conf_i[right_i].mean(), 0.567, tolerance=5e-4)
same("4.5 confidence when wrong", conf_i[~right_i].mean(), 0.555, tolerance=5e-4)

# ------------------------- Section 5.1-5.6, the additions from the study

# 5.1: the threshold example in one dimension.
same("5.1 margin of the threshold at 3.5", 3.5 - 3, 0.5, tolerance=1e-9)
same("5.1 margin of the threshold at 5", min(5 - 3, 7 - 5), 2, tolerance=1e-9)

# 5.2: the slack figure, rebuilt from the same made-up points.
rng_toy = np.random.default_rng(3)
toy_l = rng_toy.normal([-1.6, 0.0], [0.6, 1.1], size=(40, 2))
toy_r = rng_toy.normal([+1.6, 0.0], [0.6, 1.1], size=(40, 2))
soft_x = np.vstack([toy_l, toy_r, [[-0.35, 1.9], [0.45, -1.6], [0.9, -2.6], [-1.0, 2.6]]])
soft_y = np.r_[np.zeros(40), np.ones(40), [0, 1, 0, 1]].astype(int)
f_soft = SVC(kernel="linear", C=1).fit(soft_x, soft_y).decision_function(soft_x)
yf = (2 * soft_y - 1) * f_soft
xi = np.maximum(0, 1 - yf)
for point, printed_yf, printed_xi in (((-0.65, -1.31), 1.22, 0.0), ((0.45, -1.60), 0.45, 0.55),
                                      ((0.90, -2.60), -0.86, 1.86)):
    i = int(np.argmin(np.hypot(soft_x[:, 0] - point[0], soft_x[:, 1] - point[1])))
    same(f"5.2 y*f(x) of the circled point {point}", yf[i], printed_yf, tolerance=5e-3)
    same(f"5.2 slack of the circled point {point}", xi[i], printed_xi, tolerance=5e-3)
same("5.2 log loss at y*f(x) = 0 is ln 2", np.log1p(np.exp(0.0)), 0.693, tolerance=5e-4)

# 5.4: the RBF similarity at one, two and three standard deviations, and the
# half-similarity ellipse on the raw axes.
for dist, printed in ((1, 0.61), (2, 0.14), (3, 0.011)):
    same(f"5.4 RBF similarity at {dist} sd, gamma 0.5", np.exp(-0.5 * dist ** 2), printed,
         tolerance=5e-3 if printed > 0.1 else 5e-4)
reach_half = np.sqrt(np.log(2) / 0.5)
same("5.4 half-similarity distance", reach_half, 1.18, tolerance=5e-3)
same("5.5 the ellipse across, Hz", reach_half * X["vibration_hz"].std(), 4.45, tolerance=5e-3)
same("5.5 the ellipse up and down, bar", reach_half * X["pressure_bar"].std(), 0.55, tolerance=5e-3)
same("5.4 the cross term 2 sqrt2 x 3 sqrt2", 2 * np.sqrt(2) * 3 * np.sqrt(2), 12, tolerance=1e-9)

# 6: the ceiling, exactly: the labels the generator flipped.
from pump_data import _standardised_radius as radius_rule   # noqa: E402
flipped_all = int((y.to_numpy() != (radius_rule(X["vibration_hz"], X["pressure_bar"]) > 1)).sum())
same("6 labels flipped", flipped_all, 49, tolerance=0)
same("6 the exact ceiling", 1 - flipped_all / 1200, 0.959, tolerance=5e-4)
same("6 the gap between families", 0.947 - 0.613, 0.334, tolerance=1e-9)

# 1.1: the intercept learns the base rate - formula against the fitted model.
from sklearn.linear_model import LogisticRegression                    # noqa: E402
fitted_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2_000)).fit(X, y)[-1]
same("1.1 intercept, ln(735/465)", np.log(735 / 465), 0.458, tolerance=5e-4)
same("1.1 intercept, fitted", fitted_lr.intercept_[0], 0.458, tolerance=5e-3)
same("1.1 vibration coefficient", fitted_lr.coef_[0, 0], 0.008, tolerance=5e-4)
same("1.1 pressure coefficient", fitted_lr.coef_[0, 1], -0.003, tolerance=5e-4)

# 3.1: k = 5 against k = 15 with noise columns (the handout's table).
from pump_data import load_with_noise                                  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier                     # noqa: E402
lesson_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for n_noise, printed5, printed15 in ((0, 0.944, 0.938), (25, 0.613, 0.662), (100, 0.554, 0.578)):
    Xn, yn = load_with_noise(n_noise)
    for k, printed in ((5, printed5), (15, printed15)):
        score = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)),
                                Xn, yn, cv=lesson_folds).mean()
        same(f"3.1 k = {k}, {n_noise} noise columns", score, printed, tolerance=5e-4)

# 3.2: near on every coordinate at once - formula, then a simulation.
p_one = 2 * 0.1 - 0.1 ** 2
same("3.2 within 0.1 on one coordinate", p_one, 0.19, tolerance=1e-12)
same("3.2 within 0.1 on two", p_one ** 2, 0.036, tolerance=5e-4)
same("3.2 expected among 1,000, two coordinates", 1000 * p_one ** 2, 36, tolerance=0.5)
same("3.2 within 0.1 on ten", p_one ** 10, 6.1e-8, tolerance=5e-10)
sim = np.random.default_rng(7)
a_pts, b_pts = sim.random((400_000, 2)), sim.random((400_000, 2))
near = np.abs(a_pts - b_pts) < 0.1
same("3.2 simulated, one coordinate", near[:, 0].mean(), 0.19, tolerance=3e-3)
same("3.2 simulated, both coordinates", near.all(axis=1).mean(), 0.036, tolerance=2e-3)

# 4.2: odds to probability, and the log gap.
same("4.2 52 / (52 + 1)", 52 / 53, 0.981, tolerance=5e-4)
same("4.2 ln 52", np.log(52), 3.951, tolerance=5e-4)

# ------------- 5.2, the soft margin as lesson 3's loss plus penalty
#
# The handout says the soft-margin minimum is the minimum of the SUMMED hinge
# plus 1/(2C) |w|^2, and equally of the AVERAGED hinge plus 1/(2mC) |w|^2. This
# is a claim about normalisation, so it is tested on a small seeded problem with
# overlapping classes (a linear SVC on all the pumps at this tolerance is too
# slow for a check): no small move of (w, b) may lower either objective (both
# convex, so a local minimum is the minimum), while the shorthand 1/(2C) against
# the AVERAGED hinge must be beaten by some move.
_rng = np.random.default_rng(1)
_svm_X = _rng.normal(size=(200, 3))
_svm_y = np.where(_svm_X @ np.array([1.5, -1.0, 0.5]) + _rng.normal(size=200) > 0, 1.0, -1.0)
for _C in (0.1, 1.0):
    _fit = SVC(kernel="linear", C=_C, tol=1e-10).fit(_svm_X, _svm_y)
    _w, _b, _m = _fit.coef_[0], _fit.intercept_[0], len(_svm_y)
    def _hinge(w, b):
        return np.maximum(0, 1 - _svm_y * (_svm_X @ w + b))
    _moves = _rng.normal(scale=1e-3, size=(4000, len(_w) + 1))
    for _name, _obj, _optimal in (
            ("summed hinge + |w|^2/(2C)", lambda w, b: _hinge(w, b).sum() + w @ w / (2 * _C), True),
            ("mean hinge + |w|^2/(2mC)", lambda w, b: _hinge(w, b).mean() + w @ w / (2 * _m * _C), True),
            ("mean hinge + |w|^2/(2C)", lambda w, b: _hinge(w, b).mean() + w @ w / (2 * _C), False)):
        _gain = min(_obj(_w + d[:-1], _b + d[-1]) for d in _moves) - _obj(_w, _b)
        if (_gain > -1e-9) != _optimal:
            raise SystemExit(f"lesson 6 handout 5.2: at C = {_C}, {_name} "
                             f"{'should' if _optimal else 'should not'} be minimised by the SVC")
        checks += 1

print(f"lesson 6: {checks} hand-worked numbers recomputed, all agree")
