# Encoding categorical variables

*M06 Feature Engineering · Part 2: Data Science · Lesson 1 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/01-encoding-categorical-variables/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/01-encoding-categorical-variables/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/01-encoding-categorical-variables/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/01-encoding-categorical-variables/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell **nominal** categories (no order) from **ordinal** ones (a natural order)<br>• use **ordinal encoding** in the right order, and spot the alphabetical-order trap<br>• use **one-hot encoding**, and handle categories that only appear in new data<br>• use **frequency** and **target (mean) encoding**, and see how target encoding leaks the answer<br>• handle **high-cardinality** columns: group rare categories, smooth, cross-fit<br>• combine several encoders in one scikit-learn **pipeline** |
| **Before you start** | [M04-06 Types, duplicates, strings and dates](../../04-data-wrangling/06-types-duplicates-strings-dates/) and [M01-01 Types of data](../../../01-math/01-statistics/01-types-of-data/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Ames Housing](https://www.openml.org/d/43926): every house sold in Ames, Iowa, 2006 to 2010 (2,930 sales; De Cock, 2011), via OpenML, with a simulated stand-in offline |

## The picture

![Bar chart of R²: 0.758 with one-hot neighbourhoods, 0.527 with neighbourhoods as arbitrary numbers and 0.523 without them.](images/neighbourhood-encodings.png)

*The same column, encoded in two ways. Turned into arbitrary numbers, the neighbourhood is worth next to nothing.*

## Why it matters

Models do arithmetic, so every input must be a number. Many of the most useful columns aren't: a neighbourhood, a kitchen rated "Good", a house style. How you turn categories into numbers can make a column useless, flip its meaning, or quietly leak the answer into your model, and none of these mistakes raises an error.

## Intuition

An encoding is a claim about the categories. One number per category claims they lie on a line, in that order, equally spaced: true enough for Poor < Fair < Typical < Good < Excellent, false for neighbourhoods. One column per category (one-hot) claims nothing about order, at the cost of many columns. Encoding a category by the average target of its members is compact and powerful, but it uses the answer, so it must be learned without looking at the rows it encodes.

To measure whether an encoding helps, the lesson borrows a **linear regression** scored by **R²** on houses it didn't see; [M08](../../../03-machine-learning/08-supervised/) covers both properly.

## Results from the lesson

| Topic | Finding |
|---|---|
| ordinal order | scikit-learn's default sorts alphabetically: [Excellent, Fair, Good, Poor, Typical] for the kitchen. Spearman with price is −0.58 instead of +0.67; with the living area, R² drops from 0.677 to 0.624 |
| the sneaky one | alphabetical codes for overall quality still correlate positively (+0.45 instead of +0.81), but R² falls from 0.765 to 0.585 |
| one-hot | with the living area, the neighbourhood as arbitrary labels 0-27 adds almost nothing (0.523 → 0.527); one-hot adds a lot (0.758, with 28 columns) |
| unseen categories | Landmark (one house) lands only in the test split: the default encoder raises an error; `handle_unknown="ignore"` gives it a row of zeros |
| frequency encoding | neighbourhood size has nothing to do with price here (Spearman −0.05), so R² stays at 0.525 |
| target-encoding leakage | a column of pure noise with 1,000 codes, encoded naively: R² +0.41 on the training houses, −0.53 on new ones. Cross-fitted (`TargetEncoder.fit_transform`), it scores 0.00, as noise should |
| rare categories | `min_frequency` of 1, 10, 20, 50 and 100 houses leaves 28, 26, 25, 18 and 14 neighbourhood columns |
| everything together | ordinal quality columns, one-hot for four small columns, target-encoded neighbourhood: R² 0.856, up from 0.523 for area alone |

## The playground

| Section | What you do |
|---|---|
| Encoder explorer | pick a column and an encoder and see the resulting columns for eight houses, and how many there are (works without a kernel) |
| Does the order matter? | price against the codes of four quality columns, in the natural or the alphabetical order (works without a kernel) |
| Rare categories | drag `min_frequency` and watch which neighbourhoods are grouped and how many columns remain (works without a kernel) |
| Target-encoding leakage lab | encode a column of pure noise naively, smoothed or cross-fitted, and compare R² on training and new houses |
| Encoding scoreboard | choose an encoding for the neighbourhood and for overall quality, add the year built, and compare the models' R² |

## Exercises

1. Ordinal-encode the exterior quality in the right order and measure its correlation with price.
2. One-hot encode house styles for three new houses, one with a style the encoder has never seen.
3. Group rare exterior materials into "Other", then frequency-encode them.
4. Target-encode neighbourhoods by hand with smoothing, learning only from the training houses.
5. Challenge: build your own encoding pipeline with at least three categorical columns and reach R² 0.80.

<details>
<summary><b>Deep dive: why cross-fitting stops target-encoding leakage</b></summary>

A naive target encoding replaces each category with the mean target of all its rows, including the row being encoded. For a category with few rows, that mean is mostly the row's own target, so the encoded column carries the answer: the model learns to trust it on the training data and fails on new data, where the encoding is just a group average. Smoothing pulls small groups toward the overall mean, which weakens the leak but doesn't remove it. **Cross-fitting** removes it: the training rows are split into folds, and each row is encoded with means computed from the *other* folds only, so no row ever sees its own target. scikit-learn's `TargetEncoder.fit_transform` does this; `fit(...).transform(...)` on the same rows does not, which is an easy mistake to make. Put the encoder inside a pipeline so that cross-validation refits it on each training part.

</details>

## Summary

- Decide first: **ordinal or nominal**, and how many categories.
- Ordinal: `OrdinalEncoder(categories=[...])` with the order spelled out. Never trust the alphabetical default.
- Nominal with few categories: **one-hot**, with `handle_unknown` set for categories that appear later.
- Many categories: group rare ones (`min_frequency`), or use **target encoding**, cross-fitted and inside a pipeline.
- Frequency encoding helps only when how common a category is matters for the target.
- Fit every encoder on the training data only, and combine them with `make_column_transformer`.

## Data and citation

De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3). The data were compiled from the Ames City Assessor's Office; the notebooks download the version listed as public on [OpenML (data set 43926)](https://www.openml.org/d/43926).

## Further reading

- scikit-learn user guide, [Encoding categorical features](https://scikit-learn.org/stable/modules/preprocessing.html#encoding-categorical-features), and the example [Target Encoder's internal cross fitting](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html).
- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *ACM SIGKDD Explorations*, 3(1): the smoothed target encoding.
- The optional [category_encoders](https://contrib.scikit-learn.org/category_encoders/) package has many more encoders (binary, hashing, leave-one-out, and others).

## Navigation

↑ [M06 Feature Engineering](../) · Next: [M06-02 Creating new features](../02-creating-new-features/) →
