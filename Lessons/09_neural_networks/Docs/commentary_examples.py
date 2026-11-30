"""Worked examples for the lesson's commentary, Docs/*_commentary.md.

Every number in the examples is computed here and written into the text by this
script, so nothing is transcribed by hand. Run it from the lesson's Docs/
folder; it prints each example's markdown; with --write it splices them into
the commentary under the slide they belong to, and with --check (run by
tools/verify_lesson.py) it fails if the commentary holds anything else.

The values are invented and deliberately small - sums a student can follow by
hand - and each example checks itself against the claim the slide makes before
it is printed.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from topics_examples import example, fmt, run  # noqa: E402


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


# --------------------------------------------------------------- slide 9
@example(9)
def one_unit_more_points():
    w1, w2, b = 1.0, 2.0, -1.0
    def term(v):                                # (−0.5) for a negative factor
        return f"({v:g})".replace("-", "−") if v < 0 else f"{v:g}"

    rows, sides = [], []
    for x1, x2 in ((0.5, 0.5), (2.0, -0.5), (0.0, 0.5)):
        z = w1 * x1 + w2 * x2 + b
        p = sigmoid(z)
        side = "class 1" if p > 0.5 else "class 0" if p < 0.5 else "on the line"
        sides.append(side)
        rows.append(f"| ({x1:g}, {x2:g}) | 1 × {term(x1)} + 2 × {term(x2)} − 1 = {z:g} | "
                    f"σ({z:g}) = {fmt(p, 3)} | {side} |".replace("(2, -0.5)", "(2, −0.5)"))
    # The sign of z decides the class; z = 0 is the line itself.
    assert sides == ["class 1", "on the line", "on the line"]
    table = "\n".join(rows)
    return f"""
### Worked example — three more points for the unit of slide 9

The same unit, $w = (1, 2)$, $b = -1$; the rule is "class 1 when $z > 0$".

| point $(x_1, x_2)$ | $z = w_1x_1 + w_2x_2 + b$ | $\\hat{{y}} = \\sigma(z)$ | class |
|---|---|---|---|
{table}

Two of the three land exactly on the line $x_1 + 2x_2 - 1 = 0$, although they look
nothing alike: the line runs through every point whose weighted sum is zero.
"""


# --------------------------------------------------------------- slide 27
@example(27)
def diamond_from_four_units():
    relu = lambda v: max(0.0, v)
    def z(x1, x2):
        return 1 - relu(x1) - relu(-x1) - relu(x2) - relu(-x2)
    # Each cell (quadrant) has its own linear formula; check it against the units.
    cells = [("$x_1 > 0$, $x_2 > 0$", "$h_1 = x_1$, $h_3 = x_2$", "$1 - x_1 - x_2$", (0.3, 0.2), lambda a, b: 1 - a - b),
             ("$x_1 < 0$, $x_2 > 0$", "$h_2 = -x_1$, $h_3 = x_2$", "$1 + x_1 - x_2$", (-0.3, 0.2), lambda a, b: 1 + a - b),
             ("$x_1 < 0$, $x_2 < 0$", "$h_2 = -x_1$, $h_4 = -x_2$", "$1 + x_1 + x_2$", (-0.3, -0.2), lambda a, b: 1 + a + b),
             ("$x_1 > 0$, $x_2 < 0$", "$h_1 = x_1$, $h_4 = -x_2$", "$1 - x_1 + x_2$", (0.3, -0.2), lambda a, b: 1 - a + b)]
    rows = []
    for cell, on, formula, (a, b), f in cells:
        assert abs(z(a, b) - f(a, b)) < 1e-12
        pt = f"({a:g}, {b:g})".replace("-", "−")
        sub = formula.strip("$").replace("x_1", f"({a:g})" if a < 0 else f"{a:g}") \
                                .replace("x_2", f"({b:g})" if b < 0 else f"{b:g}")
        rows.append(f"| {cell} | {on} | {formula} | at {pt}: ${sub} = {fmt(z(a, b), 1)}$ |")
    for corner in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        assert z(*corner) == 0
    table = "\n".join(rows)
    return f"""
### Worked example — a diamond from four units

Two inputs, four ReLU units: $h_1 = \\max(0, x_1)$, $h_2 = \\max(0, -x_1)$,
$h_3 = \\max(0, x_2)$, $h_4 = \\max(0, -x_2)$, and the output's sum
$z = 1 - h_1 - h_2 - h_3 - h_4$. Their lines, $x_1 = 0$ and $x_2 = 0$, cut the plane
into four cells. The rule: in each cell keep the units that are on, substitute, and
read $z$.

| cell | units on | $z$ in that cell | one point, substituted |
|---|---|---|---|
{table}

In every cell $z$ is a tilted plane, so $z = 0$ is a straight side: in the first,
$x_1 + x_2 = 1$. Together the four rows say $z = 1 - |x_1| - |x_2|$, and the accepted
region $z > 0$ is a diamond with its corners at $(\\pm 1, 0)$ and $(0, \\pm 1)$,
exactly where the boundary crosses the units' lines.
"""

# --------------------------------------------------------------- slide 34
@example(34)
def one_step_with_a_zero_input():
    w1, w2, b, x1, x2, y, alpha = 1.0, 2.0, -1.0, 0.0, 1.0, 0, 0.5
    z = w1 * x1 + w2 * x2 + b
    p = sigmoid(z)
    blame = p - y
    g1, g2, gb = blame * x1, blame * x2, blame
    n1, n2, nb = w1 - alpha * g1, w2 - alpha * g2, b - alpha * gb
    p_new = sigmoid(n1 * x1 + n2 * x2 + nb)
    assert g1 == 0 and n1 == w1 and p_new < p
    loss, loss_new = -math.log(1 - p), -math.log(1 - p_new)
    assert loss_new < loss
    return f"""
### Worked example — one step where the other input is 0

The unit of slide 9 sees the point $(0, 1)$, true label $y = 0$, with $\\alpha = 0.5$.

| | weight from $x_1$ | weight from $x_2$ | bias |
|---|---|---|---|
| input | {x1:g} | {x2:g} | 1 |
| blame = $(\\hat{{y}} - y) \\times$ input | {fmt(blame, 3)} × {x1:g} = {fmt(g1, 3)} | {fmt(blame, 3)} × {x2:g} = {fmt(g2, 3)} | {fmt(blame, 3)} × 1 = {fmt(gb, 3)} |
| new value = old − {alpha:g} × blame | {w1:g} − {alpha:g} × {fmt(g1, 3)} = {fmt(n1, 3)} | {w2:g} − {alpha:g} × {fmt(g2, 3)} = {fmt(n2, 3)} | −1 − {alpha:g} × {fmt(gb, 3)} = {fmt(nb, 3).replace("-", "−")} |

Forward first: $z = 0 + 2 - 1 = {z:g}$ and $\\hat{{y}} = \\sigma({z:g}) = {fmt(p, 3)}$. After the
step, $\\hat{{y}} = {fmt(p_new, 3)}$ and the loss falls from ${fmt(loss, 3)}$ to ${fmt(loss_new, 3)}$. The weight
from $x_1$ has not moved: its input was 0.
"""


# --------------------------------------------------------------- slide 35
@example(35)
def a_mini_batch_of_two():
    w1, w2, b, alpha = 1.0, 2.0, -1.0, 0.5
    pts = ((1.0, 1.0), (0.0, 1.0))
    blames = [sigmoid(w1 * x1 + w2 * x2 + b) - 0 for x1, x2 in pts]
    g1 = sum(bl * x1 for bl, (x1, _) in zip(blames, pts)) / 2
    g2 = sum(bl * x2 for bl, (_, x2) in zip(blames, pts)) / 2
    gb = sum(blames) / 2
    n1, n2, nb = w1 - alpha * g1, w2 - alpha * g2, b - alpha * gb
    assert abs(g1 - blames[0] / 2) < 1e-12 and abs(g2 - gb) < 1e-12
    # The mean of the blames is the gradient of the mean loss, J.
    def J(a, c, d):
        return sum(-math.log(1 - sigmoid(a * x1 + c * x2 + d)) for x1, x2 in pts) / 2
    num = (J(w1, w2 + 1e-6, b) - J(w1, w2 - 1e-6, b)) / 2e-6
    assert abs(num - g2) < 1e-6
    r = [fmt(v, 3) for v in blames]
    return f"""
### Worked example — a mini-batch of two

The unit of slide 9 and a mini-batch of two points, $(1, 1)$ and $(0, 1)$, both
labelled 0, with $\\alpha = {alpha:g}$. Each example gets its own blame; each weight
averages them; then one step.

| | weight from $x_1$ | weight from $x_2$ | bias |
|---|---|---|---|
| blame from $(1, 1)$: ${r[0]} \\times$ input | {r[0]} × 1 = {r[0]} | {r[0]} × 1 = {r[0]} | {r[0]} |
| blame from $(0, 1)$: ${r[1]} \\times$ input | {r[1]} × 0 = 0 | {r[1]} × 1 = {r[1]} | {r[1]} |
| mini-batch's blame, their average | ({r[0]} + 0) / 2 = {fmt(g1, 3)} | ({r[0]} + {r[1]}) / 2 = {fmt(g2, 3)} | ({r[0]} + {r[1]}) / 2 = {fmt(gb, 3)} |
| new value = old − {alpha:g} × average | 1 − {alpha:g} × {fmt(g1, 3)} = {fmt(n1, 3)} | 2 − {alpha:g} × {fmt(g2, 3)} = {fmt(n2, 3)} | −1 − {alpha:g} × {fmt(gb, 3)} = {fmt(nb, 3).replace("-", "−")} |

The blames at $z$ are $\\sigma(2) = {r[0]}$ and $\\sigma(1) = {r[1]}$. The weight from $x_1$
moves half as far as with $(1, 1)$ alone: the second point carried $x_1 = 0$ and gave
it no blame.
"""

# --------------------------------------------------------------- slide 44
@example(44)
def softmax_three_scores():
    z = (1.0, 1.0, 0.0)
    e = [math.exp(v) for v in z]
    total = sum(e)
    p = [v / total for v in e]
    assert abs(sum(p) - 1) < 1e-12 and abs(p[0] - p[1]) < 1e-12
    shifted = [math.exp(v + 3) for v in z]
    p_shift = [v / sum(shifted) for v in shifted]
    assert all(abs(a - b) < 1e-12 for a, b in zip(p, p_shift))
    rows = "\n".join(f"| {k} | {z[k]:g} | {fmt(e[k], 3)} | {fmt(e[k], 3)} ÷ {fmt(total, 3)} = {fmt(p[k], 3)} |"
                     for k in range(3))
    return f"""
### Worked example — softmax with a tie

Three scores, two of them equal.

| class | score $z$ | $e^z$ | probability $= e^z \\div$ total |
|---|---|---|---|
{rows}

The total is $2.718 + 2.718 + 1 = {fmt(total, 3)}$. The two tied scores share the top
equally, {fmt(p[0], 3)} each, and the probabilities add up to 1 (0.999 here only
because each is rounded to three places). Add 3 to every score and
nothing changes: each $e^z$, and the total, is multiplied by $e^3$.
"""


if __name__ == "__main__":
    run(__file__)
