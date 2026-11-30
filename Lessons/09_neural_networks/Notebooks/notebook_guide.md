---
title: "Lesson 9 — What Each Notebook Shows"
subtitle: "Notebook guide, lesson 9 — Technologies for Artificial Intelligence"
author: "Fabio Antonini — Università degli Studi dell'Aquila"
date: "Lesson 9 · academic year 2026/27 · three notebooks"
---

> A short guide to this lesson's notebooks. For each one: what it is for, the
> concepts in the order they appear, the numbers worth noticing, and **the two-minute
> version**, a summary to read before running it or to come back to afterwards.
> Every number here comes from the committed output of the notebook it belongs to.

---

# Notebook 01 — `01_from_one_line_to_a_hidden_layer`

## From one line to a hidden layer

**What it is for.** To see what one unit can do, what it cannot, and what changes when
several units sit side by side in a hidden layer. scikit-learn throughout; no
TensorFlow needed.

**The data.** Meridian Instruments' acceptance test, 3,000 sensors on two axes, split
2,250 to train and 750 to test; and the two-channel drift problem, 800 sensors in four
clouds.

**The concepts, in order.**

1. **Look first.** Standardised, the accept region is a circle of radius 1.25. The test
   rig records 3% of verdicts wrongly, so 0.97 is the best expected accuracy.
2. **One line.** Logistic regression scores **0.5507** on the test sensors, against
   **0.5480** for always saying "accepted". The fit did not fail: a line cannot
   enclose a region.
3. **One unit by hand.** With $w = (1, 2)$, $b = -1$: the point $(1, 1)$ gives
   $\hat{y} = 0.8808$, the point $(1, 0)$ sits on the line at exactly 0.5.
4. **The drift problem.** A line scores exactly **0.5000**. Two ReLU units written down
   by hand score **0.9938** on all 800 sensors, and the hidden-space plot shows why:
   the hidden layer moved the data until one line was enough.
5. **Training finds the weights, sometimes.** `MLPClassifier`, twenty runs per size:
   two hidden units reach 0.99 in **6 of 20** runs, four in **17**, eight in **all
   20**.
6. **Back to the acceptance test.** Mean of five runs: 1 unit 0.6048, 2 units 0.7392,
   4 units 0.8821, **8 units 0.9445**, 16 units 0.9549. The boundary grows from a line
   to a strip, a four-sided fence and an eight-sided one.
7. **Where the corners come from.** Each hidden unit is a line. Of the eight, **4**
   cross the accepted region, all within 0.19 of the centre, each crossed twice:
   **8 corners**. The other four lie 1.84 to 4.38 away and make no corner. The
   corners sit on the lines; the number of sides is not one per unit.
8. **What it was worth:** from 0.5507 to 0.9445, **39.4 points**.

**The two-minute version.** *One unit is one straight line, and on a problem whose
answer is a disc a line scores what saying "accepted" to everyone scores. A hidden
layer moves the data into new coordinates where a line is enough; two units written by
hand solve the drift problem. Training finds such weights more reliably as the layer
widens, and eight hidden units take the acceptance test from 0.55 to 0.94, 39 points,
three short of the ceiling.*

---

# Notebook 02 — `02_a_network_in_keras`

## A network in Keras, on handwritten digits

**What it is for.** To build, train and read a network layer by layer in Keras, the
library lesson 10 uses, and to measure what a hidden layer is worth on real data.

**The data.** The 8×8 handwritten digits bundled with scikit-learn: 1,077 to train,
360 to validate, 360 to test.

**The concepts, in order.**

1. **The network in three lines**: 64 inputs, a hidden layer of 32 ReLU units, 10
   softmax outputs; **2,410** parameters, checked by hand.
2. **Training, watched**: 34 mini-batches of 32 per epoch, 2,040 steps in 60 epochs.
   Validation accuracy 0.2667 after one epoch, **0.9639** after sixty (one run).
3. **What `fit` does inside, in TensorFlow**: `tf.GradientTape` records the forward
   pass of the hand-built drift network on the sensor (1.5, −0.1) and runs it
   backwards. The blames match the slides: **14.29** for the weight from a, 0 for the
   unit that was off; one step with α = 0.01 takes ŷ from 0.9526 to **0.4712**.
4. **Softmax**: ten probabilities adding up to 1. An easy 6 gets 0.991; the mistake the
   network was least sure about gives no digit more than a third; and a 4 is called a 7
   with probability **0.920**: confidence is not correctness.
5. **Is the hidden layer worth it?** The baseline, always answering the most common
   digit, scores **0.1028**. Mean of three runs on the validation set: softmax
   alone **0.9324**, one hidden layer of 32 **0.9602**, of 64 0.9611.
6. **The number of the lesson**: on the sensors the hidden layer is worth **39.4
   points**, on the digits **2.8**.

**The two-minute version.** *Keras lists the layers, compile picks the loss and the
optimiser, fit runs the training loop in mini-batches. Softmax turns ten scores into
ten probabilities, which say how sure the network is, not how right. On the digits a
hidden layer adds 2.8 points over softmax alone, against 39 on the sensors: a weighted
sum of pixels already does most of the work, the sensor's two offsets only matter together.
Fit the linear model first; the gap tells you whether you needed a network.*

---

# Notebook 03 — `03_training_in_practice`

## Training in practice

**What it is for.** The four things that most often go wrong, each shown on the digits,
and the property of dense networks lesson 10 starts from.

**The concepts, in order.**

1. **The learning rate**, two hidden layers of 64, plain SGD, 60 epochs, one run each:
   α = 0.001 reaches **0.4806** and is still learning; α = 0.5 reaches **0.9722**;
   α = 2.0 stays at **0.1000**, guessing. Looking inside explains the flat line: at
   α = 2.0, **49 of 64** units of the first hidden layer and **all 64** of the second
   are dead, outputting 0 for every image, so the network gives every image the same
   answer.
2. **Memorising**: two layers of 512 on 300 digits, **301,066** weights and biases.
   Training accuracy 1.000; validation loss lowest at **epoch 13**, 0.1725, then
   0.2419 by epoch 200, 1.4 times higher, while validation accuracy (0.9472) hides
   it.
3. **Two remedies**, three runs each, on the test set: no remedy 0.9426, early stopping
   0.9463 (39 epochs), early stopping and dropout 0.9481. The differences sit inside
   the spread; early stopping certainly saved time.
4. **Six sigmoid layers**: validation accuracy **0.1000** after 80 epochs; the same with
   ReLU **0.9611**. The sigmoid's slope is at most 0.25, and the blame shrinks at every
   layer: the vanishing gradient.
5. **Shuffled pixels**: 0.9602 as written, 0.9630 shuffled, three runs each. A dense
   network does not notice.

**The two-minute version.** *Try learning rates a factor of ten apart before blaming
the network. A network with far more weights than examples memorises, and the
validation loss says so before the accuracy does; early stopping and dropout help a
little and early stopping saves time. Here a deep sigmoid stack never learned, because
the blame shrinks at every layer; ReLU fixed it. And a dense network cannot tell a digit from its
pixels shuffled, which is where lesson 10 begins.*

---

# The atoms — `atoms.ipynb`

## Lesson 9, one call at a time

Lesson 9's atoms run on the lesson's own data, where the slides' numbers come from:
Meridian's acceptance test and drift sensors, and the handwritten digits; atoms 1, 9,
11 and 14 use a point or three that a pencil can follow. Each atom asks for a prediction
before its code cell, and every cell says in a comment why each step is there. The
notebook runs in about fifteen seconds. In class atoms 1-7 can replace notebook 1,
atoms 8-12 notebook 2, and atoms 13-17 notebook 3: the "Notebook N, live" slides name
both.

| # | Atom | Lesson source |
|--|--------------------------|------------------------|
| 1 | One unit by hand: 0.8808, 0.2689, and 0.5 on the line | *The unit and its line*; *One unit, by hand* |
| 2 | The circle of radius 1.25: the fitted spreads 0.39 and 3.057, semi-axes 1.28 and 1.23 | *Meridian's acceptance test*; *2,250 sensors, raw and standardised* |
| 3 | One line on a disc: v = −2.70 − 0.14u, 0.5507 against 0.5480 | *What one line is worth*; *No line encloses a region* |
| 4 | The hand-built network, 0.9938; without the ReLU, z = −21 for every sensor and 0.5000 | *Two units, written down rather than trained*; *Without the ReLU, two layers are one* |
| 5 | The new coordinates: one line on (h₁, h₂) scores 0.9738 | *What the hidden layer actually did*; *The hidden layer classified nothing* |
| 6 | Two units from eight starts: two reach 0.9938, five stop near 0.74, one at 0.5000 | *Letting training find the weights*; *Two units are enough, but training often misses the solution* |
| 7 | Eight hidden lines: 4 cross the accepted region, 8 corners | *The boundary at 1, 2, 4 and 8 units*; *Each hidden unit is a line* |
| 8 | Mini-batches on the sensors: 12 per epoch, 11 of 200 and one of 50 | *Mini-batches and epochs* |
| 9 | One gradient step, at (1, 1) and at (1, 0): w₂'s blame is 0.5 × 0 | *The loss and the gradient step*; *Reading the step* |
| 10 | Backpropagation by hand, 14.29 and −0.95, against 18 forward passes by nudging | *Backpropagation by hand*; *Backpropagation, in four lines* |
| 11 | Softmax by hand: 0.665, 0.245, 0.090; two classes give σ(z₁ − z₀) = 0.731 | *Softmax in words, with three scores*; *Why the difference of the two scores* |
| 12 | Parameter counts 650, 2,410, 4,810; the baseline 0.1028 | *The digit network, drawn*; *Is the hidden layer worth it here?* |
| 13 | SGD at four rates, ten epochs: 0.1222, 0.6972, 0.9472, 0.1000 | *A rate too small looks like a network too small* |
| 14 | A rising loss with a flat accuracy: 0.877, 1.069, 1.773 at 0.667 | *Reading the two curves* |
| 15 | `Dropout(0.4)` looked at: zeros and 1.667 in training, nothing dropped in prediction | *Two remedies for overfitting*; *Dropout, drawn* |
| 16 | The vanishing gradient measured: first-to-last ratio 0.0006 with sigmoids, 0.57 with ReLU | *The vanishing gradient* |
| 17 | Shuffled pixels for logistic regression: 0.9556 both ways, 0.0639 if only validation is shuffled | *Nothing notices* |
