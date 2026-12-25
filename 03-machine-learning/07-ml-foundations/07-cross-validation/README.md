# Cross-validation

*M07 ML Foundations · Part 3: Machine Learning · Lesson 7 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/07-cross-validation/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/07-cross-validation/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/07-cross-validation/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/07-cross-validation/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see how much a single split's score depends on luck<br>• run **k-fold cross-validation** by hand and with `cross_val_score`<br>• report **mean ± standard deviation** and choose the number of folds<br>• **shuffle** and **stratify** folds<br>• use `cross_validate` and **repeated** cross-validation<br>• compare models on the **same folds**<br>• keep related rows together with **group** cross-validation<br>• respect time order with **time-series** cross-validation<br>• get an honest score for a tuned model with **nested** cross-validation |
| **Before you start** | [M07-03 Train/validation/test splits](../03-train-validation-test-splits/), [M07-06 Classification metrics](../06-classification-metrics/) |
| **Time** | about 70 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab (the bike data is about 280 kB, downloaded once) |
| **Data** | Wine (178 wines, 13 measurements, 3 cultivars; bundled with scikit-learn), with simulated repeated measurements for the group example; daily bike rentals in Washington D.C., 2011-2012 (UCI; a simulated stand-in offline) |

## The picture

![Five rows, one per fold, showing which wines are used for training (blue) and for testing (red): each wine is red exactly once.](images/five-folds.png)

*Every row of the data gets its turn in the test set, exactly once.*

## Why it matters

On a small dataset, one train/test split gives a score that depends heavily on which rows happened to land in the test set. Choose between models with that score and you partly choose by luck. Cross-validation tests every row once, with a model that never saw it, and averages the results: a steadier score and a measure of its spread. It only tells the truth, though, if the folds mimic how the model will be used: on new patients, on future days, on a mix of classes.

## Intuition

Cut the data into k folds. Each fold takes a turn as the test set while the model trains on the rest; the k scores are averaged. The folds must copy reality. If the file is sorted, shuffle. If classes are unequal, stratify. If several rows belong to one patient, keep them in one fold, or the model is tested on people it has already seen. If rows are ordered in time, train on the past and test on the future. And if the same cross-validation also **chose** the model, its best score is flattered by that choice; a second, outer loop gives the honest number.

## Results from the lesson

Logistic regression (standardised) and a decision tree on Wine; a random forest on the bike data:

| Topic | Finding |
|---|---|
| one split is noisy | over 200 random 70/30 splits, the tree scores anywhere from 0.741 to 1.000 (logistic regression 0.926 to 1.000) |
| k-fold | 5-fold accuracy of logistic regression: 0.989 ± 0.014 |
| steadier mean | the tree's 5-fold mean is about 2.6 times steadier than one split (std 0.017 vs 0.044), at the same centre, about 0.91 |
| number of folds | from k = 2 to 20, each model trains on 89 to 169 wines; the tree's fold std grows from 0.04 to 0.11 as the test folds shrink |
| sorted file | unshuffled 3-fold CV scores 0.30: the first fold's training set has no cultivar-0 wines. Stratified folds give 0.98 |
| same folds | logistic regression beats the tree on 8 of 10 folds; against 5 nearest neighbours it wins 4 and ties 6 |
| groups | 4 simulated measurements per wine: random folds say 1.000 for 1 nearest neighbour, `GroupKFold` about 0.94 (0.955 on the original wines) |
| time series | shuffled folds promise an MAE of about 430 bikes a day; the real future gives about 780; `TimeSeriesSplit` says about 920 |
| nested CV | tuning the tree over 32 settings: best score 0.944, nested estimate 0.877; over 10 shuffles the best score is about 2 points too high. With shuffled labels, the best setting still claims 0.422 against a 0.399 majority baseline; nested CV says 0.371 |

## The playground

| Section | What you do |
|---|---|
| Fold visualiser | press play on six kinds of cross-validation (sorted, shuffled, stratified, random vs group folds on repeated measurements, time series) and watch each fold's score appear (works without a kernel) |
| How many folds? | slide k from 2 to 20: the fold scores spread out, the means hardly move (works without a kernel) |
| One split vs cross-validation | 200 single splits against 100 cross-validations, for three models (works without a kernel) |
| Nested cross-validation | step through 5 outer folds: the inner folds, the score of every setting, the chosen one and its honest outer score (works without a kernel) |
| Quiz: which splitter? | seven situations: shuffled k-fold, stratified, group, time series, repeated or nested? |

## Exercises

1. Make k folds by hand with a permutation and `np.array_split`, and pass them to `cross_val_score` (0.966 ± 0.028).
2. The sorted-file trap for the tree: 0.21 unshuffled, 0.92 stratified.
3. Compare 1 and 15 nearest neighbours on the same 50 folds: 15-NN wins 23, ties 15, loses 12.
4. Groups again, with 3 noisier measurements per wine: random folds are 6 points too optimistic for the tree.
5. `TimeSeriesSplit` with a 14-day gap: shorter training sets, about the same error; spring 2012 is still the hardest fold.
6. Challenge: nested CV for nearest neighbours: 0.983 non-nested (k = 27) vs 0.972 nested, and the outer folds choose k = 13, 9, 22, 8 and 10.

## Choosing at a glance

| If... | Use |
|---|---|
| classification | `StratifiedKFold(5 or 10, shuffle=True)` |
| regression with independent rows | `KFold(5 or 10, shuffle=True)` |
| several rows per patient, user, store... | `GroupKFold` (or `StratifiedGroupKFold`) |
| rows ordered in time | `TimeSeriesSplit` (with `gap` if the newest data arrives late) |
| small data, noisy comparisons | `RepeatedStratifiedKFold`, the same folds for every model |
| a score for a tuned model | nested CV: `cross_val_score(GridSearchCV(...), X, y, cv=outer)` |

<details>
<summary><b>Deep dive: why "best of many" is optimistic, and why the fold standard deviation is only a rough guide</b></summary>

**Selection bias.** A cross-validated score is the true performance plus noise: which rows happened to be in which fold. Suppose 32 settings all had exactly the same true accuracy, and the noise in each score had standard deviation σ. The best of the 32 scores would then be, on average, about **2.07 σ above** the truth: that's the expected maximum of 32 independent standard normal values (for 200 candidates it is 2.75 σ). In real searches the candidates differ and their noise is correlated (they share folds), so the bias is smaller, but it's always upwards, and it grows with the number of candidates and with σ (small data, unstable models). The lesson saw this: about 2 points on average for 32 tree settings on Wine, and a "better than chance" score on labels with no signal at all. Nested cross-validation avoids it because the outer test folds play no part in the choice: the choice is made inside, and the outer score measures the whole procedure. (Varma and Simon, 2006; Cawley and Talbot, 2010.)

**The fold standard deviation.** The k fold scores are not independent: any two training sets share (k − 2)/(k − 1) of their rows, so the models are similar and their errors correlated. That's why "mean ± 2 · std / √k" is not a real confidence interval for the mean, and in fact no estimator of the variance of k-fold cross-validation is unbiased in general (Bengio and Grandvalet, 2004). Use the fold standard deviation as a rough measure of how much the score moves between test sets, use **repeated** cross-validation to steady the mean, and compare models **fold by fold** on the same folds, where the shared noise cancels.

</details>

## Summary

- One split's score depends on luck; on small data, cross-validate and report mean ± std.
- k = 5 or 10; more folds means smaller, noisier test folds and more fits.
- Shuffle when the file may be sorted; stratify for classification.
- Compare models on the same folds and look at the per-fold differences.
- Groups (patients, users, repeated measurements) stay together; time flows forwards.
- The best score of a search is optimistic; nested CV, or a test set used once, gives the honest number.

## Data and citation

- Aeberhard, S., & Forina, M. (1992). [Wine](https://doi.org/10.24432/C5PC7J). UCI Machine Learning Repository, CC BY 4.0; bundled with scikit-learn (`load_wine`). The repeated measurements in the group example are simulated from it.
- Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2(2-3), 113-127. Data set: [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, CC BY 4.0.

## Further reading

- scikit-learn, [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html), with a visual guide to every splitter.
- scikit-learn, [Nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).
- Sudhir Varma and Richard Simon (2006), "[Bias in error estimation when using cross-validation for model selection](https://doi.org/10.1186/1471-2105-7-91)", *BMC Bioinformatics* 7, 91.
- Gavin Cawley and Nicola Talbot (2010), "[On over-fitting in model selection and subsequent selection bias in performance evaluation](https://jmlr.org/papers/v11/cawley10a.html)", *Journal of Machine Learning Research* 11.
- Yoshua Bengio and Yves Grandvalet (2004), "[No unbiased estimator of the variance of K-fold cross-validation](https://jmlr.org/papers/v5/grandvalet04a.html)", *Journal of Machine Learning Research* 5.

## Navigation

← Previous: [M07-06 Classification metrics](../06-classification-metrics/) · ↑ [M07 ML Foundations](../) · Next: [M07-08 Hyperparameter tuning](../08-hyperparameter-tuning/) →
