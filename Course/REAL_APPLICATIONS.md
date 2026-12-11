---
title: "Where These Models Work"
subtitle: "Technologies for Artificial Intelligence — real applications of what the course teaches"
author: "Fabio Antonini — Università degli Studi dell'Aquila"
date: "Academic year 2026/27 · not examinable · reading time about 20 minutes"
---

> Not examinable. It answers one question a student fairly asks after ten lessons
> without a language model in them: is any of this still used? It is, widely, and
> this document shows where.

---

# Where these models work

## Why a computer scientist should read this

Most of what is written about artificial intelligence today is about large
language models (LLMs). That makes it easy to conclude that everything before
them is history, and that this course taught the previous subject.

The conclusion is wrong, and it is wrong in a way that matters to anyone about to
work in the field. A large share of the machine learning that runs in production
makes decisions on **rows of numbers** — transactions, sensor readings, clicks,
lab results — or on **images**. For those problems, the models in this course are
not the old option. They are often the right one: cheaper to run, easier to
explain, easier to audit, and, on tabular data, frequently more accurate.

Each section below takes one family of models, gives two or three documented
uses, says *why that model* and not another, and names the lesson that teaches
it. Every case cites a published source, listed at the end. Where a lesson
already has a supplementary reading about applications, this document points to
it rather than repeating it.

## The map

| Family | A documented use | Lesson |
|---|---|---|
| Linear and logistic regression | credit scorecards; click prediction for advertising at Google | 3, 4 |
| k-nearest neighbours (k-NN) | similarity search behind recommendation and image search | 6 |
| Naive Bayes | the spam filters of the early 2000s | 6 |
| Support vector machines (SVM) | text categorisation | 6 |
| Decision trees and forests | body-part recognition in the Kinect sensor | 7 |
| Gradient-boosted trees | the default for tabular data in industry and competitions | 7 |
| Matrix factorisation, principal component analysis (PCA) | the Netflix Prize recommenders; eigenfaces | 8 |
| Clustering and anomaly detection | customer segmentation; the isolation forest | 8 |
| Multilayer perceptron (MLP) | the ranking networks behind YouTube recommendations | 9 |
| Convolutional neural network (CNN) | cheque reading in banks; diabetic eye screening | 10 |
| The methodology of lessons 1, 2 and 5 | what went wrong with a hospital sepsis alert and Google Flu Trends | 1, 2, 5 |

---

## 1. Linear and logistic regression (lessons 3 and 4)

**Credit scoring.** Much of consumer credit is still decided by a logistic
regression on a few dozen engineered features, called a scorecard. The reasons
are legal and practical rather than technical: a refused applicant is owed an
explanation, the model must be auditable years later, and a coefficient makes
drift readable. Lesson 3's supplementary reading, *Where Linear Models Still Win*,
tells this story in full, with clinical risk scores, insurance pricing and
econometrics beside it.

**Advertising at Google's scale.** In 2013 a Google team published how its
search advertising system predicted the probability that an advert would be
clicked (McMahan et al., 2013). The core model was logistic regression, trained
online, one example at a time, on billions of events, with a variant of gradient
descent that drives most coefficients to exactly zero. The paper is a good read
after lessons 3 and 4: the model is the one you derived, and almost all the
engineering is about scale, sparsity and calibration — whether a predicted 3%
really means 3 clicks in 100.

**Why this family.** It is fast to train and to serve, its output is a
probability, and every coefficient can be read and challenged. When the features
are well built, the accuracy lost to a more flexible model is often small.

## 2. k-NN, Naive Bayes and support vector machines (lesson 6)

**Nearest neighbours at scale.** "Customers who liked this also liked",
reverse image search and duplicate detection are all nearest-neighbour queries:
something turns each item into a point, and the answer is whatever lies closest.
At billions of points the exact search of lesson 6 is too slow, so production
systems use approximate indexes. FAISS, the open-source library released by
Facebook AI Research, is one of the most used (Johnson et al., 2017). Lesson 6's
supplementary reading, *Finding Neighbours at Scale*, explains how these indexes
work.

**Naive Bayes against spam.** In 2002 Paul Graham's essay *A Plan for Spam* argued
that combining the spam probabilities of individual words was enough to filter
email well, and reported a filter that missed fewer than 5 spams in 1,000 with no
legitimate mail lost, on his own mail (Graham, 2002). He was not the first to
use Bayes' rule on email, but the essay made the approach practical, and by the
end of that year, Graham noted, most new open-source filters were naive Bayes
classifiers. It is lesson 6's
model exactly: counts per word, a product of probabilities, and an independence
assumption that is false and works anyway.

**Support vector machines for text.** Thorsten Joachims showed in 1998 that
SVMs, trained on word counts, categorised news articles better than the methods
then in use, and explained why: text has thousands of features, few of them
irrelevant, and a maximum-margin classifier copes well with that (Joachims,
1998). Linear SVMs on text remained a standard baseline for the following two
decades.

**Why this family.** k-NN needs no training and adapts the moment new items are
added; Naive Bayes trains by counting and updates cheaply per user; a linear SVM
is fast and robust when features vastly outnumber examples.

## 3. Trees and ensembles (lesson 7)

**The Kinect body tracker.** Microsoft's Kinect sensor for the Xbox, sold from
2010, had to find a player's body parts in every depth frame in real time. The
published method labels each pixel as one of 31 body parts with a **random
decision forest**, trained on synthetic depth images rendered from motion
capture (Shotton et al., 2011). A forest was chosen because each tree is a few
comparisons per pixel, which fits a games console's budget, and because many
trees averaged are far more stable than one — lesson 7's argument, shipped in a
consumer product.

**Gradient boosting as the default for tables.** XGBoost, published in 2016
(Chen & Guestrin, 2016), and the libraries that followed it are the usual first
choice for fraud scoring, churn, pricing and ranking on tabular data. A
benchmark of 45 tabular datasets found tree ensembles still ahead of deep
networks on medium-sized tables, even before counting their much lower training
cost, and traced why: trees ignore uninformative columns and fit irregular
functions easily (Grinsztajn et al., 2022). Lesson 7's supplementary reading,
*The Right to an Explanation*, covers what happens when such a model refuses
someone credit.

**Why this family.** No scaling, mixed feature types, missing values handled,
strong accuracy out of the box, and importances that — used with the caution
lesson 7 teaches — point at what the model relies on.

## 4. Unsupervised learning (lesson 8)

**Segmentation.** Grouping customers by behaviour is one of the oldest deployed
uses of clustering, in retail, insurance and advertising. Lesson 8's
supplementary reading, *Segmentation and Inferred Categories*, gives the history
and the problems it raises when an inferred group is used to decide something
about a person.

**Low-rank structure in recommendations.** The Netflix Prize, a public
competition from 2006 to 2009 to improve the company's film recommendations, was
won by teams whose strongest single ingredient was **matrix factorisation**:
describe each user and each film by a few hidden factors, and predict a rating
as their product (Koren et al., 2009). It is the same idea as PCA — a large table
summarised by a few directions — applied to a table that is mostly empty.
Earlier, the eigenfaces method had recognised faces by projecting them onto the
principal components of a set of face images (Turk & Pentland, 1991).

**Anomaly detection.** The isolation forest builds random trees and flags points
that are isolated after few splits, because unusual points are easy to separate
from the rest (Liu et al., 2008). It is in scikit-learn as `IsolationForest` and
is a common first tool for fraud, intrusion and equipment monitoring, where
labelled anomalies are rare or absent. Lesson 8 runs it beside two other
detectors and shows the catch: it finds what is easy to isolate, and on the
lesson's accounts that was the resellers, not the account takeovers it was
meant to find. Which detector to deploy depends on what kind of odd you are
looking for.

**Why this family.** Labels are expensive and often do not exist. These methods
find structure, compress it and flag what does not fit, with nobody marking the
rows first.

## 5. Neural networks (lesson 9)

**Recommendations at YouTube.** Google described in 2016 how YouTube chose
videos to recommend: one network narrows millions of videos to a few hundred
candidates, a second ranks them, and both are **multilayer perceptrons** — dense
layers of the kind lesson 9 builds — fed with embeddings of watch history,
searches and user features (Covington et al., 2016). The same year Google
published *Wide & Deep*, which joins a linear model and an MLP to recommend apps
in its store (Cheng et al., 2016): lesson 3 and lesson 9 in one system.

**Why this family.** An MLP pays off when many inputs act together, as lesson 9's
"39 against 2.8" showed, and when there is enough data to fit it. Recommendation
data has both. Where neither holds, lesson 9 also showed, a linear model does
nearly as well.

## 6. Convolutional networks (lesson 10)

**Reading cheques.** In the late 1990s a convolutional network developed at AT&T
Bell Labs read the handwritten amounts on bank cheques; the 1998 paper that
describes it reports it in commercial use in NCR's cheque-reading systems,
processing millions of cheques for several US banks (LeCun et al., 1998). It is
the direct ancestor of the networks in lesson 10.

**Screening for diabetic eye disease.** In 2016 a Google team trained a CNN on
128,175 retinal photographs, each graded several times by ophthalmologists, to
detect diabetic retinopathy, a leading cause of blindness (Gulshan et al., 2016).
In 2018 the United States Food and Drug Administration (FDA) authorised IDx-DR,
the first device allowed to give a screening result from retinal images with no
specialist reading them; its pivotal trial enrolled 900 patients at 10 primary
care sites (U.S. Food and Drug Administration, 2018).

Industrial visual inspection — the setting of lesson 10's wafer defects — uses
the same networks, with transfer learning when labelled defects are few, as
lesson 10 measured.

**Why this family.** A convolution builds in the two facts lesson 10 tested: what
matters in an image is local, and it can appear anywhere. Lesson 10's
supplementary reading, *Facial Recognition and Its Regulation*, covers the most
contested use.

## 7. Where real systems break: the methodology of lessons 1, 2 and 5

The models above work. The documented failures are mostly failures of
evaluation and data, which is why the course spends three lessons on them.

**A sepsis alert, validated elsewhere.** A sepsis prediction model shipped
inside a widely used hospital records system was reported by its vendor with an
area under the curve (AUC) between 0.76 and 0.83. An independent validation at
the University of Michigan, on more than 27,000 patients, measured 0.63 (Wong et
al., 2021). Part of the gap came from how the outcome was defined — lesson 2's
question of what a label means — and the accompanying editorial argued for
external validation before deployment, which is lesson 5's argument.

**Google Flu Trends.** Launched in 2008 to estimate influenza from search
queries, it overestimated flu prevalence in 100 of 108 weeks between August 2011
and September 2013 (Lazer et al., 2014). The authors name two causes a student of
this course will recognise: a model fitted to many search terms over few
seasons, and inputs that changed underneath it as the search engine itself
changed.

**Hidden technical debt.** A Google paper argues that in a real system the model
is a small box surrounded by data collection, feature extraction, monitoring and
configuration, and that most of the maintenance cost lives outside the box
(Sculley et al., 2015). Leakage, drift and unchecked dependencies — lesson 1's
77% and lesson 2's borrowed test values — are where it accrues.

---

## What to take from it

**Every family in this course is in production today.** None of the systems
above needs a language model, and several of them decide things about people's
money, health and safety.

**The model is chosen for the problem, not for its age.** Logistic regression
where an explanation is owed, trees where the data is a table, nearest
neighbours where the answer is "something like this", convolutions where the
input is an image.

**The failures that make the news are methodological.** The sepsis model and
Google Flu Trends failed on labels, validation and drift, not on the choice of
algorithm. That is the part of the course that transfers to every model you will
ever use, language models included.

---

## References

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In
*Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785

Cheng, H.-T., Koc, L., Harmsen, J., Shaked, T., Chandra, T., Aradhye, H., et al.
(2016). Wide & deep learning for recommender systems. In *Proceedings of the 1st
Workshop on Deep Learning for Recommender Systems* (pp. 7–10).
https://doi.org/10.1145/2988450.2988454

Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube
recommendations. In *Proceedings of the 10th ACM Conference on Recommender
Systems* (pp. 191–198). https://doi.org/10.1145/2959100.2959190

Graham, P. (2002, August). *A plan for spam*. https://www.paulgraham.com/spam.html

Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models
still outperform deep learning on typical tabular data? In *Advances in Neural
Information Processing Systems 35, Datasets and Benchmarks Track*.
https://arxiv.org/abs/2207.08815

Gulshan, V., Peng, L., Coram, M., et al. (2016). Development and validation of a
deep learning algorithm for detection of diabetic retinopathy in retinal fundus
photographs. *JAMA, 316*(22), 2402–2410. https://doi.org/10.1001/jama.2016.17216

Joachims, T. (1998). Text categorization with support vector machines: Learning
with many relevant features. In *Machine Learning: ECML-98* (pp. 137–142).
Springer. https://doi.org/10.1007/BFb0026683

Johnson, J., Douze, M., & Jégou, H. (2017). *Billion-scale similarity search with
GPUs* [Preprint]. arXiv. https://arxiv.org/abs/1702.08734

Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for
recommender systems. *Computer, 42*(8), 30–37. https://doi.org/10.1109/MC.2009.263

Lazer, D., Kennedy, R., King, G., & Vespignani, A. (2014). The parable of Google
Flu: Traps in big data analysis. *Science, 343*(6176), 1203–1205.
https://doi.org/10.1126/science.1248506

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning
applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324.
https://doi.org/10.1109/5.726791

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *Proceedings
of the 8th IEEE International Conference on Data Mining* (pp. 413–422).
https://doi.org/10.1109/ICDM.2008.17

McMahan, H. B., Holt, G., Sculley, D., et al. (2013). Ad click prediction: A view
from the trenches. In *Proceedings of the 19th ACM SIGKDD International Conference
on Knowledge Discovery and Data Mining* (pp. 1222–1230).
https://doi.org/10.1145/2487575.2488200

Sculley, D., Holt, G., Golovin, D., et al. (2015). Hidden technical debt in
machine learning systems. In *Advances in Neural Information Processing Systems
28* (pp. 2503–2511).

Shotton, J., Fitzgibbon, A., Sharp, T., Cook, M., Finocchio, M., Moore, R.,
Kipman, A., & Blake, A. (2011). Real-time human pose recognition in parts from
single depth images. In *Proceedings of the IEEE Conference on Computer Vision and
Pattern Recognition* (pp. 1297–1304). https://doi.org/10.1109/CVPR.2011.5995316

Turk, M., & Pentland, A. (1991). Eigenfaces for recognition. *Journal of
Cognitive Neuroscience, 3*(1), 71–86. https://doi.org/10.1162/jocn.1991.3.1.71

U.S. Food and Drug Administration. (2018, April 11). *FDA permits marketing of
artificial intelligence-based device to detect certain diabetes-related eye
problems* [Press release].

Wong, A., Otles, E., Donnelly, J. P., et al. (2021). External validation of a
widely implemented proprietary sepsis prediction model in hospitalized patients.
*JAMA Internal Medicine, 181*(8), 1065–1070.
https://doi.org/10.1001/jamainternmed.2021.2626
