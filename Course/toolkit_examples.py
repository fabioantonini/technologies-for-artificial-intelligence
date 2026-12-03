"""Recompute every worked example in MATHEMATICAL_TOOLKIT.md from its raw inputs,
and check that every "Lesson N, section X" pointer names a section that exists.

Run from the repository root:

    .venv/bin/python Course/toolkit_examples.py

Each check starts again from the numbers printed in the example's statement, never
from the appendix's intermediate results, so a slip in a printed step is caught.
Exits non-zero on the first disagreement.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
DOC = (ROOT / "Course" / "MATHEMATICAL_TOOLKIT.md").read_text(encoding="utf8")
FAILS: list[str] = []


def shown(label: str, value: float, text: str) -> None:
    """The appendix must print `text`, and `text` must be `value` rounded."""
    decimals = len(text.split(".")[1]) if "." in text else 0
    ok_round = round(value, decimals) == float(text.replace(",", ""))
    ok_doc = text in DOC
    status = "ok " if ok_round and ok_doc else "BAD"
    print(f"  [{status}] {label:<52} {value:>12.6f}  printed {text}")
    if not ok_round:
        FAILS.append(f"{label}: computed {value}, printed {text}")
    if not ok_doc:
        FAILS.append(f"{label}: {text!r} not found in the appendix")


print("Linear algebra")
u, v = np.array([3.0, 4.0]), np.array([2.0, 1.0])
shown("dot product u.v", u @ v, "10")
shown("L2 norm of u", np.linalg.norm(u), "5")
shown("L1 norm of u", np.abs(u).sum(), "7")
shown("cosine of the angle", (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)), "0.894")
p, q = np.array([1.0, 2.0]), np.array([4.0, 6.0])
shown("Euclidean distance", np.linalg.norm(p - q), "5")
shown("Manhattan distance", np.abs(p - q).sum(), "7")
A = np.array([[2.0, 1.0], [1.0, 1.0]])
shown("det A", np.linalg.det(A), "1")
assert np.allclose(np.linalg.inv(A), [[1, -1], [-1, 2]])
X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
y = np.array([1.0, 2.0, 2.0])
theta = np.linalg.solve(X.T @ X, X.T @ y)
shown("normal equation intercept", theta[0], "0.667")
shown("normal equation slope", theta[1], "0.5")
r = y - X @ theta
shown("residual . column of ones", r.sum(), "0")
shown("residual . x", r @ X[:, 1], "0")
C = np.array([[1.0, 0.8], [0.8, 1.0]])
ev = np.sort(np.linalg.eigvalsh(C))[::-1]
shown("largest eigenvalue, r = 0.8", ev[0], "1.8")
shown("smallest eigenvalue, r = 0.8", ev[1], "0.2")
shown("condition number", ev[0] / ev[1], "9")

print("Calculus and optimisation")
w = 5.0
grad = 2 * (w - 3)
shown("f'(5) for (w-3)^2", grad, "4")
w1 = w - 0.25 * grad
shown("after one step, alpha 0.25", w1, "4")
w2 = w1 - 0.25 * 2 * (w1 - 3)
shown("after two steps", w2, "3.5")
shown("contraction factor 1 - alpha c", 1 - 0.25 * 2, "0.5")
shown("gradient of w1^2 + 3 w2^2, first", 2 * 1.0, "2")
shown("gradient of w1^2 + 3 w2^2, second", 6 * 1.0, "6")
xx, ww, bb, yy = 2.0, 0.5, -1.0, 1.0
z = ww * xx + bb
a = 1 / (1 + math.exp(-z))
shown("chain rule: z", z, "0")
shown("chain rule: sigmoid(0)", a, "0.5")
shown("chain rule: dL/dz = a - y", a - yy, "-0.5")
shown("chain rule: dL/dw = (a - y) x", (a - yy) * xx, "-1")
shown("convexity: f(2) for x^2", 2.0**2, "4")
shown("convexity: average of f(1), f(3)", (1 + 9) / 2, "5")
shown("sigmoid slope bound to the sixth", 0.25**6, "0.000244")
shown("one over that", 1 / 0.25**6, "4096")
# Lagrange: minimise x^2 + y^2 subject to x + y = 2
xs = ys = 1.0
shown("Lagrange: multiplier 2x", 2 * xs, "2")
shown("Lagrange: minimum value", xs**2 + ys**2, "2")

print("Probability")
pb = 0.2
shown("Bernoulli mean", pb, "0.2")
shown("Bernoulli variance p(1-p)", pb * (1 - pb), "0.16")
shown("standard error, p 0.8, m 100", math.sqrt(0.8 * 0.2 / 100), "0.04")
shown("z-score of 80, mean 50, sd 10", (80 - 50) / 10, "3")
shown("normal mass within 3 sd", norm.cdf(3) - norm.cdf(-3), "0.997")
prev, sens, fpr = 0.01, 0.9, 0.05
post = prev * sens / (prev * sens + (1 - prev) * fpr)
shown("Bayes: P(ill | positive)", post, "0.154")
shown("Bayes: true positives per 1,000", 1000 * prev * sens, "9")
shown("Bayes: false positives per 1,000", 1000 * (1 - prev) * fpr, "49.5")
shown("independence: two fair coins", 0.5 * 0.5, "0.25")
ll5 = 10 * math.log(0.5)
ll7 = 7 * math.log(0.7) + 3 * math.log(0.3)
shown("log-likelihood at p = 0.5", ll5, "-6.931")
shown("log-likelihood at p = 0.7", ll7, "-6.109")
shown("odds at p = 0.8", 0.8 / 0.2, "4")
shown("log-odds at p = 0.8", math.log(4), "1.386")
shown("sigmoid of 1.386", 1 / (1 + math.exp(-math.log(4))), "0.8")
shown("e^0.693, the odds multiplier", math.exp(0.693), "2")
s = np.array([2.0, 1.0, 0.0])
sm = np.exp(s) / np.exp(s).sum()
shown("softmax first", sm[0], "0.665")
shown("softmax second", sm[1], "0.245")
shown("softmax third", sm[2], "0.090")

print("Statistics")
vals = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
shown("mean", vals.mean(), "5")
shown("population sd (divide by m)", vals.std(), "2")
shown("sample sd (divide by m - 1)", vals.std(ddof=1), "2.138")
a1, b1 = np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 7.0])
da, db = a1 - a1.mean(), b1 - b1.mean()
shown("sum of products of deviations", (da * db).sum(), "5")
shown("sum of squared deviations, first", (da**2).sum(), "2")
shown("sum of squared deviations, second", (db**2).sum(), "12.667")
shown("Pearson r", np.corrcoef(a1, b1)[0, 1], "0.993")
xu = np.array([-1.0, 0.0, 1.0])
shown("r between x and x squared", np.corrcoef(xu, xu**2)[0, 1], "0")
data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 30], dtype=float)
q1, q3 = np.percentile(data, [25, 75])
shown("first quartile", q1, "3")
shown("third quartile", q3, "7")
shown("IQR", q3 - q1, "4")
shown("upper fence Q3 + 1.5 IQR", q3 + 1.5 * (q3 - q1), "13")

print("Information and impurity")
shown("-ln 0.9", -math.log(0.9), "0.105")
shown("-ln 0.1", -math.log(0.1), "2.303")
shown("entropy of a fair coin, nats", math.log(2), "0.693")
shown("Gini of 6 against 4", 1 - (0.6**2 + 0.4**2), "0.48")
shown("Gini of 5 against 5", 1 - (0.5**2 + 0.5**2), "0.5")

print("Penalties")
wv = np.array([3.0, -4.0])
shown("squared L2 norm of w", (wv**2).sum(), "25")
shown("L1 norm of w", np.abs(wv).sum(), "7")
shown("Ridge charge, lambda 0.1", 0.1 * (wv**2).sum(), "2.5")
shown("Lasso charge, lambda 0.1", 0.1 * np.abs(wv).sum(), "0.7")

print("Convolution")
sig = np.array([0, 0, 1, 1, 1, 0], dtype=float)
ker = np.array([-1, 1], dtype=float)
out = np.array([sig[i:i + 2] @ ker for i in range(len(sig) - 1)])
assert out.tolist() == [0, 1, 0, 0, -1], out
shown("output length n - f + 1", len(out), "5")
shown("output size floor((H + 2p - f)/s) + 1", (6 + 0 - 2) // 1 + 1, "5")

print("Pointers")
handouts = {}
for d in sorted((ROOT / "Lessons").iterdir()):
    h = next(p for p in sorted((d / "Docs").glob("*.md"))
             if not p.name.endswith(("_concepts.md", "_commentary.md")))
    handouts[int(d.name[:2])] = set(re.findall(r"^#{2,3} (\d+(?:\.\d+)?)[.\s]",
                                                h.read_text(encoding="utf8"), re.M))
pointers = re.findall(r"L(\d+) §(\d+(?:\.\d+)?)", DOC)
for lesson, section in pointers:
    if section not in handouts[int(lesson)]:
        FAILS.append(f"pointer L{lesson} §{section}: no such section")
print(f"  {len(pointers)} pointers checked")

if FAILS:
    print("\nFAILED:")
    for f in FAILS:
        print("  -", f)
    sys.exit(1)
print("\nEvery number recomputed and every pointer resolved.")
