# Overfitting, underfitting and the bias-variance trade-off

*M07 ML Foundations · Part 3: Machine Learning · Lesson 4 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/04-overfitting-underfitting-bias-variance/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • recognise **underfitting** and **overfitting** from training and validation errors<br>• draw and read a **validation curve** (error against complexity)<br>• draw and read a **learning curve** (error against training size), and decide whether more data will help<br>• explain **bias** and **variance**, and check **error = bias² + variance + noise** numerically<br>• choose a remedy: more data, more or less flexibility, regularisation, averaging |
| **Before you start** | [M07-03 Train, validation and test splits](../03-train-validation-test-splits/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | simulated points around a sine curve (so that the truth is known); California Housing (20,640 districts, via scikit-learn; a simulated stand-in offline) |

## The picture

![Three fits to the same 20 points: a straight line that is too simple, a smooth curve that is about right, and a wild curve through nearly every point.](images/under-and-overfitting.png)

*Too simple, about right, too flexible. The wild curve has the lowest training error and by far the worst validation error.*

## Why it matters

Every model is a compromise between missing the pattern and memorising the noise. The training error can't tell the two apart: it always rewards more flexibility. Knowing how to read validation and learning curves tells you which failure you have, and therefore what to do next: collecting more data helps an overfitting model and does nothing for an underfitting one; a bigger model helps an underfitting model and makes an overfitting one worse. Choosing wrongly wastes weeks.

## Intuition

Fit many models of the same kind, each on a different sample of data from the same source. If even their **average** misses the truth, the model family is too rigid: that's **bias**. If they **disagree** wildly with each other, each one is chasing the quirks of its own sample: that's **variance**. A straight line through a wave has high bias; a wiggly degree-15 polynomial through 20 noisy points has huge variance. The best model is the one whose bias and variance add up to the least, and noise sets a floor that no model can go below.

## Results from the lesson

| Topic | Finding |
|---|---|
| three fits | degree 1: training MSE 0.19, validation 0.30 (underfits); degree 3: 0.074 / 0.099, near the 0.09 noise floor; degree 15: 0.024 / about 28 million (overfits) |
| validation curve | the best degree is 3; validation error rises slowly to degree 8, then explodes |
| learning curves | degree 1 converges at about 0.27 whatever the data; degree 9 falls from 18 (15 points) to 0.089 (500 points) |
| bias-variance | degree 1: bias² 0.20, variance 0.04; degree 3: 0.005 / 0.03; degree 9: 0.9 / about 4,400; bias² + variance + noise matches the measured error at every degree |
| real data | California Housing trees: best depth 10 (validation MSE 0.443, 714 leaves); depth 3 has high bias, unlimited depth high variance; test MSE 0.447 |

## The playground

| Section | What you do |
|---|---|
| The degree slider | slide the degree from 0 to 15; see the fit and both error curves (works without a kernel) |
| The error surface in 3D | rotate validation error over degree and training size; switch to training error or the gap (works without a kernel) |
| Bias-variance lab | pick the degree, the number of points and the noise; see 40 fits and the bias², variance and noise bars |
| Taming a degree-15 polynomial | slide the ridge penalty from 0 to 1000 (works without a kernel) |
| Complexity lab on real data | trees or nearest neighbours on California Housing, with 100 to 12,384 training districts |
| Diagnose the model | eight sets of errors and curves: underfitting, overfitting, good fit or something's wrong? |

## Exercises

1. Compare degree 1 and degree 12 and name the one that overfits.
2. Build a validation curve and find the best degree.
3. Read a learning curve for linear regression on California Housing (underfitting: both errors meet at 0.525).
4. Write a bias-variance simulator and use it on nearest neighbours (best `k` = 3 for 20 points).
5. Tune `k` on validation, refit, and test once (test MSE 0.391).
6. Challenge: show that bagging cuts the variance of a deep tree by about half.

## Diagnosis at a glance

| Symptom | Diagnosis | Try |
|---|---|---|
| training and validation errors both high, close together | underfitting (high bias) | a more flexible model, better features, less regularisation |
| low training error, much higher validation error | overfitting (high variance) | more data, a simpler model, regularisation, averaging |
| both near the noise level or a strong reference | good fit | better data, new information |
| validation error lower than training error, or too good to be true | suspicious | check the split and look for leakage |

<details>
<summary><b>Deep dive: where the decomposition comes from, and when the U-curve breaks</b></summary>

Let the data be y = f(x) + ε, with noise ε of mean 0 and variance σ², and let f̂(x) be the model trained on a random training set. Write f̄(x) for the average of f̂(x) over all possible training sets. At a new point,

y − f̂(x) = (f(x) − f̄(x)) + (f̄(x) − f̂(x)) + ε.

Square and average over training sets and noise. The first term is a constant, the second has mean 0 by definition of f̄, and ε is independent of the training set, so every cross term averages to 0. What remains is (f(x) − f̄(x))² + E[(f̂(x) − f̄(x))²] + σ²: **bias² + variance + noise**. The lesson checks this numerically for polynomials of degree 0 to 9 and finds agreement to two or three decimals.

The decomposition is exact only for squared error; for classification losses there are several competing versions. And the classic U-shaped curve isn't the whole story: very large models trained past the point where they fit the training data exactly (for example, neural networks with far more parameters than examples) can see their test error **fall again** as they grow, a phenomenon called **double descent** (Belkin et al., 2019). It doesn't break the decomposition; it shows that the variance of huge models trained in particular ways can be much smaller than their size suggests. For the models in this part of the course, the U-curve is the right mental picture.

</details>

## Summary

- **Underfitting** = high bias: both errors high. **Overfitting** = high variance: a large gap between training and validation error.
- **Validation curves** find the right complexity; **learning curves** tell you whether more data will help.
- **Expected error = bias² + variance + noise.** Flexibility trades bias for variance; noise is a floor.
- Complexity knobs include the degree, tree depth, `k`, the number of features and regularisation strength; the diagnosis is the same for all.
- Choose the complexity on validation data and test once, as in M07-03.

## Data and citation

- The sine data is simulated in the notebooks.
- Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291-297. The California Housing data, from the 1990 US census, via scikit-learn's `fetch_california_housing`.

## Further reading

- scikit-learn, [Validation curves: plotting scores to evaluate models](https://scikit-learn.org/stable/modules/learning_curve.html): `validation_curve` and `learning_curve`, with the bias-variance picture.
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani, *An Introduction to Statistical Learning*, section 2.2 (assessing model accuracy and the bias-variance trade-off); free at [statlearning.com](https://www.statlearning.com/).
- Trevor Hastie, Robert Tibshirani and Jerome Friedman, *The Elements of Statistical Learning*, chapter 7 (model assessment and selection); free at the [authors' site](https://hastie.su.domains/ElemStatLearn/).
- Mikhail Belkin, Daniel Hsu, Siyuan Ma and Soumik Mandal (2019), "[Reconciling modern machine-learning practice and the classical bias-variance trade-off](https://doi.org/10.1073/pnas.1903070116)", *PNAS* 116(32), the paper that named double descent.

## Navigation

← Previous: [M07-03 Train, validation and test splits](../03-train-validation-test-splits/) · ↑ [M07 ML Foundations](../) · Next: [M07-05 Regression metrics](../05-regression-metrics/) →
