# Feature scaling revisited and data leakage

*M06 Feature Engineering · Part 2: Data Science · Lesson 4 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/04-scaling-and-data-leakage/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/04-scaling-and-data-leakage/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/04-scaling-and-data-leakage/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/04-scaling-and-data-leakage/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • apply the golden rule: **fit every step on training data only**<br>• build a scikit-learn **Pipeline** with a **ColumnTransformer** for mixed columns<br>• put **scaling** inside the pipeline, and see when it matters<br>• catch **target leakage**, **preprocessing before the split** and **time leakage**<br>• check a score with a leakage checklist |
| **Before you start** | [M04-07 Scaling, normalization and transforms](../../04-data-wrangling/07-scaling-normalization-transforms/) and [M06-01 Encoding categorical variables](../01-encoding-categorical-variables/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the Titanic passenger list (via seaborn); the [German credit data](https://doi.org/10.24432/C5NC77) (1,000 loans, via OpenML, CC BY 4.0) with one **made-up** leaky column; the [Bike Sharing](https://doi.org/10.24432/C5W894) hours from M06-02 (CC BY 4.0). Each has a simulated stand-in offline |

## The picture

![Bar chart of accuracy with a single column: "collection letters" reaches 0.911, every other column is close to 0.70, the score of always answering "good".](images/too-good-to-be-true.png)

*One column (made up for this lesson) is suspiciously good. Banks send collection letters only after a customer falls behind: that's a leak, not a clue.*

## Why it matters

A model is only useful on data it hasn't seen. When information from the test rows, from the future, or from the answer itself slips into training, the score is too good to be true and the model disappoints in real use. Leakage is one of the most common reasons a model that looked great fails, and it's easy to cause without noticing.

## Intuition

The test rows stand in for the future, so nothing may learn from them: not the model, and not the imputer, encoder, scaler or feature selector in front of it. A pipeline bundles all those steps, so that cross-validation refits every one of them on each fold's training rows. Beyond the pipeline, two questions catch most other leaks: *would I know this column at the moment I need the prediction?* and *does my split look like real use?*

The lesson borrows a **logistic regression** and a **k-nearest-neighbours** model to measure the effects; [M08](../../../03-machine-learning/08-supervised/) covers them properly.

## Results from the lesson

| Topic | Finding |
|---|---|
| Titanic pipeline | impute, one-hot and scale inside a pipeline: test accuracy 0.789, 5-fold 0.796 (always "died": 0.616). Preprocessing all rows first: also 0.796. This leak is tiny |
| scaling | for two credit applicants, the loan amount is 99.98% of the raw distance; 15-nearest neighbours scores 0.691 unscaled (below the 0.700 baseline) and 0.724 scaled |
| target leakage | Titanic + `alive`: 1.000. Credit 0.750 → 0.913 with the made-up `collection_letters`; that column alone scores 0.911, every real number column about 0.70 |
| selection before the split | 200 rows × 5,000 noise columns, coin-flip target: picking 20 columns with all rows gives 0.795; inside the pipeline 0.545 (the truth: 0.5) |
| time leakage | bike rentals, 5-nearest neighbours (R²): shuffled hours 0.837, whole days 0.809, past → future 0.422. Dropping `day_number` scores lower on shuffled hours (0.766) but higher on the future (0.567): the leaky test picks the wrong features |

## The playground

| Section | What you do |
|---|---|
| Leaky or honest? | switch five pipelines between their leaky and honest versions, against a baseline (works without a kernel) |
| Who are my neighbours? | see a loan's 15 nearest neighbours in raw units and after scaling (works without a kernel) |
| Three ways to split time | see which days each cross-validation tests, with its score (works without a kernel) |
| The noise lab | choose rows, noise columns and how many to keep; compare selecting before the split and inside the pipeline |
| How loud is a leak? | make the made-up credit column more or less leaky and watch the score |

## Exercises

1. Score each Titanic column on its own and find the leak.
2. Fit a scaler on the training passengers and apply it to the test passengers.
3. Rewrite a leaky credit model as an honest pipeline with a ColumnTransformer.
4. Repeat the noise experiment with other sizes.
5. Train on 2011, forecast 2012: does `day_number` help?
6. Challenge: an honest credit model that beats the baseline by 3 points, checked for leaks.

<details>
<summary><b>Deep dive: why the noise leak is so large</b></summary>

With 200 rows, the correlation between a random column and a coin flip has a standard deviation of about 1/√200 ≈ 0.07. Among 5,000 such columns, the most extreme ones reach ±0.2 to ±0.3 purely by chance. Selecting the top 20 with all rows keeps exactly those columns, whose luck holds in the test folds because the test folds were part of the selection. Twenty weak "signals" of 0.25 add up to a model that looks 80% accurate. Inside the pipeline, each fold selects its own top 20 from its 160 training rows; their luck doesn't carry over to the other 40 rows, and the score falls back to chance. This is the textbook example in Hastie, Tibshirani and Friedman (section 7.10.2, "The wrong and right way to do cross-validation"). The leak shrinks with more rows and fewer candidate columns, but any choice made by looking at the target belongs inside the cross-validation.

</details>

## Summary

- **Fit every step on training data only**: imputers, encoders, scalers, selectors and vocabularies all learn from data.
- A **Pipeline** with a **ColumnTransformer** makes cross-validation honest and gives you one object for new data.
- Distance-based models need **scaling**; put the scaler in the pipeline.
- **Target leakage**: drop any column that's only known after the outcome.
- **Preprocessing before the split** ranges from harmless to huge; **time series** need splits that test on the future.
- A score that's too good to be true usually is.

## Data and citation

- Titanic passenger list as distributed with seaborn (`seaborn.load_dataset("titanic")`), originally compiled from the passenger records of the *Titanic*.
- Hofmann, H. (1994). [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77) [Dataset]. UCI Machine Learning Repository, CC BY 4.0; loaded from OpenML (`credit-g`). The `collection_letters` column is **made up** for this lesson and is not part of the data set.
- Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2(2-3), 113-127. Data set: [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, CC BY 4.0.

## Further reading

- scikit-learn, [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html): data leakage and pipelines, with examples.
- Trevor Hastie, Robert Tibshirani and Jerome Friedman, [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/) (free PDF), section 7.10.2 on the wrong and right way to cross-validate.
- Shachar Kaufman, Saharon Rosset, Claudia Perlich and Ori Stitelman (2012), "Leakage in data mining: formulation, detection, and avoidance", *ACM Transactions on Knowledge Discovery from Data* 6(4).
- Sayash Kapoor and Arvind Narayanan (2023), "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns* 4(9): a survey of leaks in published research.

## Navigation

← Previous: [M06-03 Text features: bag of words and TF-IDF](../03-bag-of-words-tf-idf/) · ↑ [M06 Feature Engineering](../) · Next: [M06-05 Feature selection](../05-feature-selection/) →
