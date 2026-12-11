---
title: "Lesson 8 — What Each Notebook Shows"
subtitle: "Notebook guide, lesson 8 — Technologies for Artificial Intelligence"
author: "Fabio Antonini — Università degli Studi dell'Aquila"
date: "Lesson 8 · academic year 2026/27 · three notebooks"
---

> A short guide to this lesson's notebooks. For each one: what it is for, the
> concepts in the order they appear, the numbers worth noticing, and **the two-minute
> version**, a summary to read before running it or to come back to afterwards.
> Every number here comes from the committed output of the notebook it belongs to.

---

# Notebook 01 — `01_kmeans_by_hand`

## k-means by hand, and how many groups there are

**What it is for.** The first notebook of the course with **no $y$ anywhere**.
Aurora, an online retailer, wants to group 2,000 customers that nobody has
labelled.

**The data.** 2,000 customers, two columns (annual spend, visits per month), four
true segments kept aside and never shown to any method.

**The concepts, in order.**

1. **Look first.** Four round clouds are visible before any algorithm runs.
2. **k-means in ten lines**: `assign` (each point to its nearest centre), `move`
   (each centre to the mean of its points), and `wcss`, the within-cluster sum of
   squares.
3. **Six customers on paper.** Starting both centres on A and B, the WCSS goes
   **220 → 56.25 → 16.6875 → 2.6667** and the algorithm stops at ABC and DEF
   (`kmeans_by_hand.png`).
4. **Two starts on the real data.** One start stops at WCSS **374.1**, another at
   **1,390.4** (`kmeans_two_starts.png`); over 30 starts, **29** reach 374.1.
   scikit-learn's `KMeans`, best of 10 starts, gives the same **374.0919**.
5. **How many groups?** The silhouette of customer B, worked by hand: $a = 1.207$,
   $b = 8.536$, $s = 0.859$ (`silhouette_one_point.png`). On the 2,000 customers the
   elbow and the silhouette both point to $k = 4$, where the silhouette peaks at
   **0.690** (`elbow_silhouette.png`).
6. **Against the truth.** Adjusted Rand index **0.985**, with the crosstab showing
   where the few disagreements are (`kmeans_vs_truth.png`).

**The two-minute version.** k-means is two moves repeated until nothing changes,
and its score can only fall, so it always stops, though not always at the best
grouping: run it from several starts and keep the best. $k$ is your choice; the
silhouette's maximum is the easiest guide. On four round clouds, k-means finds the
true segments almost exactly.

---

# Notebook 02 — `02_merge_trees_and_dbscan`

## When groups are not round: a merge tree, and DBSCAN (density-based spatial clustering of applications with noise)

**What it is for.** A dataset built so that k-means **cannot** solve it, a dense
core of bots inside a ring of humans, and the method that can.

**The data.** 1,500 website sessions, duration and pages viewed; 180 bots (12%),
generated around the same centre as the humans with a much smaller spread.

**The concepts, in order.**

1. **k-means with $k = 2$**: ARI **−0.046**, all 180 bots in one cluster together
   with 780 humans. Its boundary is always a straight line.
2. **A tree of merges** on eight points: merges at heights 0.671, 0.894, 1.166,
   1.275, 1.333, then a jump to 7.193; cutting below the jump gives three groups
   (`merge_tree.png`).
3. **Ward linkage on the sessions**: ARI **−0.062**, the same failure as k-means
   (`round_methods_fail.png`).
4. **DBSCAN drawn** on twelve points with `eps = 0.9`, `min_samples = 4`: 4 core,
   4 border, 4 noise (`dbscan_points.png`).
5. **Choosing `eps`** with the k-distance plot: only **65** sessions have their 10th
   neighbour beyond 0.30 (`k_distance_plot.png`).
6. **DBSCAN on the sessions**: ARI **0.941**; all 180 bots in one group, 1,303 of
   1,320 humans in the other, 4 humans with the bots, **13** noise sessions, all
   humans, 2 in the gap around the core and 11 on the ring's outer edge
   (`dbscan_result.png`).
7. **The silhouette prefers the wrong answer**: 0.401 for k-means' split, −0.106
   for DBSCAN's correct one; **99.2%** of the ring's points have a negative
   silhouette.

**The two-minute version.** k-means and Ward both look for compact groups, so on a
core inside a ring both cut the picture in half. DBSCAN groups by how crowded a
neighbourhood is, needs no $k$, and is allowed to say "noise". The silhouette,
the only score available without labels, rewards compactness and so preferred
the wrong answer here.

---

# Notebook 03 — `03_pca_and_anomalies`

## Principal component analysis (PCA), and the anomalies a 2-D plot cannot show

**What it is for.** Finding how many numbers really vary in an 8-column table, and
using that to catch fraudulent accounts that look ordinary on every column.

**The data.** 2,000 accounts, 8 columns driven by 3 hidden tendencies, with 40
planted anomalies.

**The concepts, in order.**

1. **Correlation**: annual spend and basket value **0.859** (`feature_correlation.png`).
2. **The widest shadow** on those two columns: variance **1.000** on the spend axis,
   **1.859** = $1 + r$ at 45°, **0.141** = $1 - r$ at 135° (`pca_shadow.png`).
   Checked against the eigenvalues of the covariance matrix and against `PCA`:
   shares **0.9297** and **0.0703**.
3. **Scree plot**: three components carry **93.5%** of the variance, the fourth
   **2.4%** (`pca_scree.png`).
4. **Every value ordinary**: 100% of the anomalies' values lie inside the genuine
   5th–95th percentile range, yet they fall off the band (`anomalies_off_the_band.png`).
5. **Reconstruction on two columns**: a genuine account at 4.70 from the middle with
   error **0.01**; an anomaly at 1.96 with error **3.75** (`reconstruction_two_columns.png`).
6. **Reconstruction error on eight columns**: flagging the worst-rebuilt 2% catches
   **37 of 40**; mean error 4.676 for anomalies against 0.431 (`reconstruction_error.png`).
   Over eight batches: **32 to 38**, median 36.
7. **2-D pictures**: on PCA's first two components the anomalies sit **1.30** from
   the middle against **2.20** for genuine accounts; t-SNE shows the same
   (`pca_tsne_anomalies.png`).
8. **Isolation Forest**, odd as easy to cut away: by hand, the account far along
   the band needs **5.5** random cuts on average, the one in the middle **19.2**
   (`isolation_cuts.png`). With the same 40 alarms it catches **0 of 40**, in six
   forests out of six, flagging genuine accounts at **5.61** from the middle
   against 2.62; the first anomaly is alarm **167**.
9. **Local outlier factor (LOF)**, odd as a thin spot beside a crowd: **34 of 40**,
   all among reconstruction error's 37.
10. **The reverse test**: 20 resellers, extreme but consistent, added; with 60 alarms
    reconstruction error catches **38** takeovers and **0** resellers, Isolation
    Forest **0** and **19**, LOF 36 and 0 (`two_kinds_of_odd.png`); the split holds
    over eight batches.
11. **A budget of alarms**: flagging nobody scores **0.980** accuracy and catches
    nothing; hits within 40 alarms are 0.925, 0.850 and 0.

**The two-minute version.** PCA finds the directions along which the data spreads
most; three of them describe Aurora's eight columns. An account that every one of
its columns calls ordinary can still break how the columns move together, and the
kept components then rebuild it badly: that catches 37 of 40. Squashed into a 2-D
picture, the same accounts sit near the middle, so looking for points at the edge
finds the wrong ones. Isolation Forest, which calls odd what is easy to cut away,
catches none of them and finds extreme-but-consistent resellers instead: every
detector carries an idea of odd, and finds only that.

---

# The atoms — `atoms.ipynb`

## Lesson 8, one call at a time

**What it is for.** Each step of the lesson on its own, as a question to answer
before running the cell: a few points where a pencil can follow it, or the lesson's
own data where the slides' numbers come from. In class, atoms 1-7 can replace
notebook 1, atoms 8-12 notebook 2, and atoms 13-19 notebook 3, in the same time.
The whole notebook runs in a few seconds.

| # | Atom | Lesson source |
|--|--------------------------|------------------------|
| 1 | Why standardise: spend makes 99.9963% of a raw squared distance, 49.3% after `StandardScaler` | *One centre per group* |
| 2 | Six customers by hand: WCSS 220, 56.25, 16.6875, 2.6667, equal to `KMeans` from the same start | *Two moves, repeated*; *Six customers, by hand* |
| 3 | The mean is the best centre: 1.3333 against 1.3633, 1.6033 and 2.0 | *Why it always stops* |
| 4 | Two starts, 374.1 against 1,390.4; one start against `n_init=10` | *Same data, two starts*; *The remedy* |
| 5 | The best WCSS only falls: 4000 = m x n at k = 1, down to 210.37 at k = 8 | *How many groups?* |
| 6 | Silhouette of B by hand, 0.859; the slip with centres gives 0.912 | *The silhouette of one point*; *as a formula* |
| 7 | ARI counts pairs: 0.9850 after renaming; agreement on 99.43% of 1,999,000 pairs | *Checking against the truth* |
| 8 | k-means' border is one straight line: ARI −0.046, 180 bots with 780 humans | *Why k-means must fail here* |
| 9 | Ward's merge heights: 0.671 = the A-B distance, then a jump to 7.193; −0.062 on the sessions | *A tree of merges*; *Eight points, five merges, one cut* |
| 10 | Core, border, noise by counting: 4, 4, 4, equal to `core_sample_indices_` | *DBSCAN*; *Core, border and noise, drawn* |
| 11 | The point counts itself; 65 not core, 52 of them border, 13 noise | *Choosing eps*; *The 13 noise sessions* |
| 12 | Silhouette on the same 1,487 sessions: 0.402 against −0.106; 99.2% of the ring negative | *The silhouette prefers the wrong answer* |
| 13 | The widest shadow three ways: 1.859 measured, as an eigenvalue, as a 0.9297 share | *The direction with the widest shadow*; *Why the peak is 1 + r* |
| 14 | The scree, 93.5% in three; the first component mixes four columns | *How many components* |
| 15 | Reconstruction by hand equals `inverse_transform`; 37 of 40 | *Rebuild each account from its shadow*; *37 of 40* |
| 16 | Precision and recall at 1%, 2%, 5%; the edge of the 2-D picture catches 0 | *37 of 40*; *Why not just plot it and look?* |
| 17 | Random cuts on 1, 2, 3, 4, 5, 20: the first cut isolates 20 in 79% of runs, 1.22 cuts against 3.91 for 3 | *Each detector has its own idea of odd*; *Isolation Forest: cut at random* |
| 18 | Isolation Forest 0 of 40, its alarms at 5.61 from the middle; LOF 34 of 40 | *Isolation Forest on the 2,000 accounts*; *LOF* |
| 19 | The reverse test: reconstruction error 38 and 0, Isolation Forest 0 and 19 | *The reverse test*; *Each detector catches its own kind* |
