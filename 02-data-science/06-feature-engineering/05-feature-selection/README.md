# Feature selection

*M06 Feature Engineering · Part 2: Data Science · Lesson 5 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/05-feature-selection/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/05-feature-selection/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/05-feature-selection/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/05-feature-selection/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain the **curse of dimensionality** and what useless columns do to models<br>• use **filter** methods: near-constant columns, near-copies, F-test and **mutual information**<br>• use a **wrapper**: recursive feature elimination (RFE, RFECV)<br>• use **embedded** methods: the **Lasso** and tree importance, checked with permutation importance<br>• keep selection inside cross-validation, and check how stable a selection is |
| **Before you start** | [M06-04 Feature scaling revisited and data leakage](../04-scaling-and-data-leakage/) and [M05-03 Bivariate analysis](../../05-eda-viz/03-bivariate-multivariate-analysis/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B) (569 tumours, 30 measurements; bundled with scikit-learn, CC BY 4.0) and the 34 number columns of Ames Housing (via OpenML; a simulated stand-in offline) |

## The picture

![Line chart of accuracy as noise columns are added: 5 nearest neighbours falls from about 0.97 to 0.85, logistic regression from about 0.98 to 0.94.](images/noise-columns.png)

*More columns aren't always better: add 1,000 columns of noise and watch both models get worse.*

## Why it matters

Every column costs something: collecting it, cleaning it, explaining it, and one more chance for the model to fit noise. Feature selection keeps the columns that earn their place. Done carelessly (with all the rows, or by reading importances at face value), it produces optimistic scores and confident stories about columns that don't deserve them.

## Intuition

There are three families. **Filters** score each column on its own, before modelling: fast, but blind to how columns work together. **Wrappers** let the model judge sets of columns: better, but slow and easy to overfit. **Embedded** methods choose while fitting: the Lasso pushes useless weights to exactly zero. In high dimensions, distances lose their meaning (the **curse of dimensionality**), so useless columns hurt distance-based models most. Whatever the method, the selection is part of the model and goes inside cross-validation.

The lesson borrows a **logistic regression**, a **linear regression** and the **Lasso** to score sets of columns; [M08](../../../03-machine-learning/08-supervised/) covers them properly.

## Results from the lesson

| Topic | Finding |
|---|---|
| baseline | all 30 tumour columns: accuracy 0.979 (always "benign": 0.627) |
| curse of dimensionality | adding 1,000 noise columns: 5 nearest neighbours 0.965 → 0.845, logistic regression 0.979 → 0.937; nearest / farthest distance among random points: 0.002 in 1 dimension, 0.905 in 1,000 |
| near-constant | 99.6% of Ames houses have `Pool_Area` = 0; `VarianceThreshold` would drop real tumour columns that just have small units |
| near-copies | 21 pairs of tumour columns above |r| = 0.9 (mean radius vs perimeter: 0.998); dropping one of each keeps 21 columns, accuracy 0.972 |
| SelectKBest | 1 column 0.909, 5 columns 0.947, 20 columns 0.984 (F-test, inside the pipeline) |
| RFE | keeps a mix of size, texture and shape; RFECV's curve is flat after about 8 columns |
| Lasso (Ames, log price) | all 34: R² 0.804; alpha 0.01 keeps 19 columns at 0.807; alpha 0.03 keeps 9 at 0.789; LassoCV keeps 24 |
| tree importance | a pure-noise column gets a non-zero impurity importance and zero permutation importance; near-copies share credit |

## The playground

| Section | What you do |
|---|---|
| How many columns? | slide `k` and see training and validation accuracy, and which columns are kept (works without a kernel) |
| The Lasso at work | slide `alpha` and watch the Ames weights reach zero, with R² (works without a kernel) |
| How similar is too similar? | the correlation threshold against columns kept and accuracy (works without a kernel) |
| The curse lab | add noise columns; compare nearest neighbours, logistic regression and selection |
| Pick your own columns | choose tumour measurements and compare with the F-test's best set of the same size |

## Exercises

1. Find the near-constant Ames columns.
2. Count near-copies at 0.95 and drop them.
3. Find the best number of columns for nearest neighbours.
4. Score RFE honestly and check how stable its choice is.
5. Choose a Lasso `alpha`: the simplest model within 0.01 of the best.
6. Challenge: an Ames price model with at most 8 columns and R² ≥ 0.78.

<details>
<summary><b>Deep dive: why the Lasso gives exact zeros</b></summary>

The Lasso minimises the squared error plus `alpha` × (|w₁| + |w₂| + ...). Think of a single weight: moving it away from zero lowers the error at some rate, and raises the penalty at the constant rate `alpha` (the slope of |w| is ±1 everywhere except at 0). If the error's rate of improvement at w = 0 is smaller than `alpha`, any move away from zero costs more than it gains, and the weight stays at **exactly** zero. Ridge regression uses w² instead, whose slope at zero is 0, so any tiny improvement in error moves the weight off zero: Ridge shrinks weights but almost never removes them. That's why the Lasso selects and Ridge doesn't ([M08-02](../../../03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/)). Because the penalty treats every weight alike, the columns must be on the same scale first: standardise inside the pipeline.

</details>

## Summary

- Useless columns hurt, distance-based models most: the **curse of dimensionality**.
- **Filters** (near-constant, near-copies, F-test, mutual information) are fast but judge one column at a time.
- **Wrappers** (RFE) judge sets of columns with the model; **embedded** methods (Lasso, trees) select while fitting.
- Check tree importances with **permutation importance**, and group near-copies first.
- Keep selection **inside** cross-validation, choose the simplest set within noise of the best, and treat it as one good set, not the truth.

## Data and citation

- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B) [Dataset]. UCI Machine Learning Repository, CC BY 4.0; bundled with scikit-learn as `load_breast_cancer`.
- De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3); loaded from OpenML (`ames_housing`).

## Further reading

- scikit-learn user guide, [Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html), and [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html).
- Isabelle Guyon and André Elisseeff (2003), "An introduction to variable and feature selection", *Journal of Machine Learning Research* 3, 1157-1182.
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani, [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free PDF), chapter 6 on subset selection and the Lasso.

## Navigation

← Previous: [M06-04 Feature scaling revisited and data leakage](../04-scaling-and-data-leakage/) · ↑ [M06 Feature Engineering](../) · Next: [M06-06 Dimensionality reduction with PCA in practice](../06-pca-in-practice/) →
