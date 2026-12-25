# Train, validation and test splits

*M07 ML Foundations · Part 3: Machine Learning · Lesson 3 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/03-train-validation-test-splits/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/03-train-validation-test-splits/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/03-train-validation-test-splits/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/03-train-validation-test-splits/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain why a model must be scored on **held-out** data<br>• split data with **`train_test_split`**, and estimate how much of a test score is **luck**<br>• keep class proportions with **stratified** splits<br>• use a **validation set** for choosing and the **test set** once, at the end<br>• split time-ordered data **by time**, and pick the right kind of split for a problem |
| **Before you start** | [M07-02 The ML workflow and the scikit-learn API](../02-ml-workflow-scikit-learn/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | Titanic passengers (891 rows, from seaborn's copy; a simulated stand-in offline); daily bike rentals in Washington D.C., 2011-2012 (UCI, CC BY 4.0; a simulated stand-in offline) |

## The picture

![Histogram of the test accuracy of one model over 200 random splits: it ranges from 0.72 to 0.87 with a mean of 0.793.](images/200-splits.png)

*Same model, same data, 200 different random splits. A single test score is one roll of the dice.*

## Why it matters

A score is only meaningful if the model hadn't seen the data it was scored on, and if that data looks like what the model will meet in real use. Get the split wrong and every number afterwards is too optimistic: the model memorises its training rows, the "best" of many models is partly the luckiest, and a forecast tested on days surrounded by training days looks far better than it will be on next month. Splitting well is cheap; finding out in production that the test score was an illusion is not.

## Intuition

Think of an exam. The **training set** is the practice questions the student studies from. The **validation set** is the mock exam used to decide how to study (which model, which settings). The **test set** is the real exam, taken once. A student graded on the practice questions they memorised, or who saw the real exam in advance, gets a grade that says nothing about what they know. And if real life will ask questions from next year's syllabus (the future) or about people they've never met (new groups), the exam must do the same.

## Results from the lesson

| Topic | Finding |
|---|---|
| why hold out | an unlimited-depth tree: 98% on its training passengers, 79% on held-out ones; the depth-3 tree (82%) and logistic regression (81%) are better on new data |
| one split is luck | the same model over 200 random 80/20 splits: 0.72 to 0.87, standard deviation 0.026; the formula √(p(1−p)/n) gives 0.030 |
| test-set size | standard deviation 0.038 with 90 test passengers, 0.015 with 446; the mean hardly changes |
| stratifying | survivors in a plain 20% test set: 31% to 46%; with `stratify=y`, always 38.5% |
| validation set | 60/20/20 split; the best depth on validation is 5 (0.843); refitted on training + validation, it scores 0.816 on the test set |
| tuning on the test set | coin-flip labels, 200 trees: the best "scores" 56% on the test set and 49% on new coin flips |
| time-based split | daily bike rentals: random split R² 0.90 (error about 490 a day); last 25% of the days, R² 0.68 (about 820 a day) |

## The playground

| Section | What you do |
|---|---|
| The score lottery | slide the test-set size from 5% to 60% and see 150 seeds' test accuracies (works without a kernel) |
| Stratify or not? | compare the share of survivors in plain and stratified test sets for each test size (works without a kernel) |
| Build a three-way split | choose validation and test shares, a seed and stratification; see where every passenger goes |
| Peeking at the test set | try up to 300 models on coin-flip labels with 30, 179 or 446 test rows, and watch the "winner" improve |
| Move the time cut-off | slide the end of training through 2011-2012 and compare the honest error with a random split's (works without a kernel) |
| Quiz: which split? | eight real situations: random, stratified, by time or by group? |

## Exercises

1. Make a stratified 80/20 split and check the survival rate of each part.
2. Write `split_three`, a stratified three-way split function with shares of the whole dataset.
3. Tune a tree's `min_samples_leaf` on the validation set, refit, and test once.
4. Measure the seed-to-seed spread of a test score, compare it with the standard-error formula, and work out how many test rows one point of precision needs (1,600).
5. Hold out 90 days of bike rentals at random and at the end: compare the errors (about 406 vs 977).
6. Challenge: compare the tree with logistic regression on 100 **paired** splits (the tree wins 92% of them).

## Which split, when?

| Situation | Split | scikit-learn |
|---|---|---|
| independent rows, classification | random, stratified | `train_test_split(..., stratify=y)` |
| independent rows, regression | random | `train_test_split(...)` |
| the model predicts the future | by time | `shuffle=False` on sorted data; `TimeSeriesSplit` |
| several rows per person, patient, shop | by group | `GroupShuffleSplit`, `GroupKFold` |
| choosing models or hyperparameters | add a validation set, or cross-validate | two `train_test_split` calls; [M07-07](../07-cross-validation/) |

<details>
<summary><b>Deep dive: how optimistic is the best of many scores?</b></summary>

Suppose you compare *k* models whose true accuracy is the same, and each measured score carries independent noise with standard deviation σ (about √(p(1−p)/n) for n test rows). The best measured score is then above the truth by roughly σ√(2 ln k) for large k, a classic result about the maximum of normal variables. With 179 test rows, σ ≈ 0.037 at p = 0.5, and for k = 200 that's up to about 0.12. In the lesson's coin-flip experiment the winner beat the average of the 200 trees by 0.08: less than the formula, because many trees make similar predictions, so their scores aren't independent. Two consequences: the optimism grows only slowly with the number of models tried (ln k), but quickly as the test set shrinks (σ ∝ 1/√n); and it never disappears. That's why the final score must come from data that took no part in the choice. Cawley and Talbot (2010) show the same effect inside cross-validation, where tuning many hyperparameters on the same folds overfits the model selection itself: nested cross-validation, in [M07-07](../07-cross-validation/), is the remedy.

</details>

## Summary

- Score models on data they **didn't learn from**; the training score rewards memorising.
- One split's score includes **luck**: about ±2√(p(1−p)/n). Small test sets give noisy answers.
- **Stratify** classification splits; split **by time** for forecasting and **by group** when rows come in groups.
- **Training** set to learn, **validation** set to choose, **test** set to report, **once**.
- Choosing by test score makes the test score optimistic, even for models that can't learn anything.

## Data and citation

- Titanic passenger list: seaborn's copy of the widely used teaching dataset (originally compiled from passenger records such as [Encyclopedia Titanica](https://www.encyclopedia-titanica.org/)).
- Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2(2-3), 113-127. Data set: [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, CC BY 4.0.

## Further reading

- scikit-learn, [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html): starts with train/test splits, then covers every splitter (stratified, grouped, time series).
- Sebastian Raschka (2018), "[Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning](https://arxiv.org/abs/1811.12808)": holdout methods, their uncertainty and how to compare models, in depth.
- Gavin Cawley and Nicola Talbot (2010), "[On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/papers/v11/cawley10a.html)", *Journal of Machine Learning Research* 11.
- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow*, chapter 2, "Create a Test Set"; its [notebooks](https://github.com/ageron/handson-ml3) are free.

## Navigation

← Previous: [M07-02 The ML workflow and the scikit-learn API](../02-ml-workflow-scikit-learn/) · ↑ [M07 ML Foundations](../) · Next: [M07-04 Overfitting, underfitting and the bias-variance trade-off](../04-overfitting-underfitting-bias-variance/) →
