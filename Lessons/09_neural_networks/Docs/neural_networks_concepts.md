---
title: "Neural Networks — Key Concepts"
subtitle: "Lesson 9 — Technologies for Artificial Intelligence"
author: "Fabio Antonini — Università degli Studi dell'Aquila"
date: "Lesson 9 · academic year 2026/27 · a one-page index"
---

An index, not a summary. Each entry says what a term means and where the handout
treats it properly. Use this to find your way back into the text, or to check
before an exercise that there is no word here you could not define.


## One neuron

**What a network adds.** Earlier models drew their boundary from a family chosen in
advance, on the original features; a network also learns new features, its hidden
units. → § 1

**Unit, or neuron.** A weighted sum of the inputs plus a bias, passed through an
activation. Lesson 4's logistic regression is one unit. → § 2.1

**Perceptron.** The 1958 ancestor: the same weighted sum, with a hard step in place of
the sigmoid. → § 2.1

**A neuron is a line.** The points a unit is undecided about, where its weighted sum is
zero, form a straight line; one unit only says which side of it a point is on. → § 2.1

**The ceiling.** When the recorded labels themselves contain mistakes at random, the
best expected accuracy is one minus the mistake rate; a finite test set can land a
little above or below it. → § 1.1

**Why one line fails on a disc.** Whatever a line gains on one side of a centred region
it gives back on the other, so the best fit barely tilts. → § 2.3


## A hidden layer

**Hidden layer.** Units between the inputs and the output, whose values nobody
labels. → § 3.2

**Rectified linear unit (ReLU).** The activation max(0, z): zero for negative z, z
itself otherwise. → § 3.2

**Exclusive-or (XOR).** True when exactly one of two conditions holds; the smallest
problem no single line can separate. Its complement (sometimes called XNOR), true when
both or neither hold, is just as inseparable. → § 3.1

**Moving the data.** A hidden layer computes new coordinates in which a single line
separates the classes. → § 3.2

**Representation learning.** Learning those new coordinates from data, rather than
designing them by hand. → § 3.2

**Why the activation is needed.** Without it, a weighted sum of weighted sums is one
weighted sum: any number of layers equals a single unit. The bend of the activation is
what lets several lines combine into a region. → § 3.2

**Forward pass.** Computing the output from the input, layer by layer: weighted sums,
then activations. → § 3.3

**Multilayer perceptron (MLP).** A network of fully connected layers; scikit-learn's
`MLPClassifier` trains one with the hidden sizes you choose. → § 3.4

**Each hidden unit is a line.** Its weights are one column of the first weight matrix;
the unit outputs zero on one side of its line and a growing value on the other, and the
output unit takes a weighted sum of those values. The boundary turns a corner where it
crosses one of these lines, so its corners, not its sides, sit on the lines. → § 3.4

**Local minimum.** A valley of the cost that is not the deepest, from which no small
step leads down. Logistic regression's cost has one valley; a network's has many, so
where training stops depends on where it started. → § 3.4

**Width and findability.** A layer just wide enough to solve a problem is often not found
by training from a random start; a wider one is found far more often. → § 3.4


## How a network learns

**The training loop.** Predict a mini-batch, measure the loss, send the blame back,
move every weight against its blame, repeat. → § 4.1

**Mini-batch.** A small random group of training examples used for one step of
training. → § 4.1

**Stochastic gradient descent (SGD).** Lesson 3's update applied to one mini-batch at a
time, with one learning rate for every weight, so the learning rate alone sets each step. → § 6.1

**Epoch.** One pass through all the mini-batches, so through every training example
once. → § 4.1

**Cross-entropy loss.** Lesson 4's log-loss: small when the prediction is close to the
truth, large when a confident prediction is wrong. → § 4.2

**Cost.** The loss L is for one example; the cost J of a mini-batch is the average of
its examples' losses, so its gradient is the average of their gradients: each example
gives every weight its own blame, and the step uses their mean. → § 4.2, § 4.3

**Gradient step.** Each weight moves against the slope of the cost with respect to it,
scaled by the learning rate: new = old − learning rate × blame. → § 4.3

**The blame on one unit.** For a sigmoid unit with cross-entropy, prediction minus truth;
each weight's share is that times the input it carried. → § 4.3

**Chain rule.** A change passed through several links is multiplied by the rate of
each: a weight's blame is the product of the rates along its path to the loss, the
last one being the input the weight carried. → § 4.3, § 4.4

**Backpropagation.** The chain rule applied layer by layer from the output back, giving
every weight its blame in one backward sweep, for about the cost of one forward pass.
It computes the blame; the gradient step is what moves the weights. → § 4.4

**Learning rate.** The step size. Too small and training is still going when it stops;
too large and it never settles. → § 6.1


## Networks in practice

**Keras.** The library used for networks in lessons 9 and 10: a list of layers, a loss
and an optimiser, then `fit`. → § 5.2

**TensorFlow.** The library underneath Keras that does the arithmetic and computes the
gradients; `tf.GradientTape` records a forward pass and runs it backwards. → § 4.4,
§ 5.2

**Dense layer.** A layer in which every unit sees every input. A network with one
hidden layer has two: the hidden layer and the output layer. → § 5.2

**Adam.** Adaptive moment estimation: gradient descent with momentum, a running average
of recent gradients, and a step scaled for each weight by the recent size of its own
gradient. → § 5.2

**Baseline.** The score of always answering the most common class; it says whether a
model has learned anything. The linear model is a different reference: it says whether
a hidden layer adds anything. → § 5.5

**Softmax.** Turns one score per class into probabilities that add up to one; with two
classes it is the sigmoid of the difference of the two scores. → § 5.3

**Confidence is not correctness.** Softmax says how sure a network is, not how often it
is right when that sure. → § 5.3

**When a hidden layer pays.** When inputs act together; when a weighted sum of the
inputs is already a strong approximation, a linear model gets most of the way. Fit the
linear model first. → § 5.5

**Memorising.** A network with far more weights than examples can store its training
answers; the validation loss shows it before the accuracy does. → § 6.2

**Early stopping.** Stop when the validation loss has not improved for a set number of
epochs, the patience, and put back the weights of the best epoch. → § 6.3

**Dropout.** During training, switch off a random fraction of the hidden units, a new
draw for every example, and scale up the rest, so no unit relies on another; off for
predictions. Like early stopping, a form of regularisation. → § 6.3

**Dead ReLU.** A ReLU unit that outputs zero for every training example: its slope is
zero wherever it is used, so it never receives blame again. The leaky ReLU keeps a
small slope for negative inputs to avoid it. → § 6.1, § 6.4

**Vanishing gradient.** The blame shrinks at every layer it passes back through; with
sigmoids, whose slope is at most a quarter, a deep stack trained with plain gradient
descent may not learn at all. The ReLU removes the small slope, not every cause. → § 6.4

**Shuffled pixels.** A dense network has no built-in notion of which pixel is next to
which, so a consistent shuffle changes nothing it can see. → § 6.5
