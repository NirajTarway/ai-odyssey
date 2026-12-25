# Handling missing values

*M04 Data Wrangling & SQL · Part 2: Data Science · Lesson 4 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/04-handling-missing-values/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/04-handling-missing-values/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/04-handling-missing-values/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/04-handling-missing-values/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • find missing values, including disguised ones, and map where they are<br>• tell apart **MCAR**, **MAR** and **MNAR** missingness<br>• drop rows or columns; fill with the mean, median or mode; fill by group; fill with **KNN**<br>• see how each method changes the distribution and relationships<br>• keep missingness as information (flags, an "Unknown" category) |
| **Before you start** | [M04-03 SQL](../03-sql-data-science/), [M00-05 pandas](../../../00-foundations/00-python/05-pandas-essentials/), and [M01-02](../../../01-math/01-statistics/02-mean-median-mode/) / [M01-03](../../../01-math/01-statistics/03-spread-variance-std-iqr/) (mean, median, spread) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the *Titanic* passenger list (891 passengers, 15 columns) as packaged with seaborn. Without internet, the notebooks use a simulated stand-in with the same columns and similar gaps, and say so. |

## The picture

![Five histograms of passengers' ages. Filling the gaps with the mean or the median adds one huge spike; filling by group or with neighbours spreads the new values out.](images/filling-the-gaps.png)

*177 missing ages, filled in five ways. The red bars are invented ages, so choose the method with care.*

## Why it matters

Almost every real dataset has gaps, and most models can't use a row with one. The quick fixes are tempting: drop the incomplete rows, or fill in the average. But dropping can change who is in your data, and filling with one number shrinks the spread and weakens every relationship. On the Titanic data, dropping every incomplete row keeps only 182 of 891 passengers, mostly from first class: a different population.

## Intuition

Think of a survey where some people skipped the income question. If they skipped at random (MCAR), the answers you have are a fair sample. If young people skipped it more often (MAR), the answers over-represent older people, but you know everyone's age, so you can correct for it. If high earners skipped it because their income is high (MNAR), the answers are biased in a way the data can't reveal. **Before choosing a fix, ask why the values are missing.**

## Methods at a glance

| Method | How | Keeps | Loses |
|---|---|---|---|
| drop rows | `dropna(subset=[...])` | the real values | rows, and possibly the representativeness of the sample |
| drop a column | `drop(columns=[...])` | everything else | the column's information |
| mean / median / mode | `fillna(s.median())` | the row count | spread; relationships with other columns |
| by group | `fillna(df.groupby(g)[c].transform("median"))` | group differences | variation within groups |
| KNN | `KNNImputer(n_neighbors=5)` on scaled features | most of the structure | some spread; needs scaling and more computing |
| flag / "Unknown" | `isna().astype(int)`; a new category | the fact that it was missing | nothing; combine with a fill |

## Results from the lesson

| Question | Answer (seaborn's Titanic data) |
|---|---|
| where are the gaps? | `deck` 77.2%, `age` 19.9% (177), `embarked` 2 passengers |
| is age missing at random? | no: 14% of first class, 6% of second, **28% of third** |
| `dropna()` on the whole table | keeps **182** of 891 passengers |
| mean filling | the mean stays 29.70, the std falls from **14.53 to 13.00**, and 29.70 becomes the most common age (177 times) |
| link with class (correlation) | recorded −0.37; mean fill −0.33; group fill −0.41; KNN about −0.39 |
| survival, age missing vs recorded | 29% vs 41%, but in third class 25% vs 24% |
| accuracy on hidden ages (exercises) | KNN and group median ~10.4 years of error; mean or median ~11.4 |

## The playground

| Section | What you do |
|---|---|
| Imputation explorer | pick a method; before and after histograms with summary statistics |
| All methods at a glance | recorded and filled-in ages for five methods (works without a kernel) |
| The missingness map | sort the passengers and watch patterns in the gaps appear (works without a kernel) |
| Who is missing? | missing rates by class, sex, survival, port and travelling alone (works without a kernel) |
| MCAR, MAR, MNAR simulator | choose the mechanism and the share missing; see which estimates are biased |

<details>
<summary><b>Deep dive: multiple imputation</b></summary>

Every single imputation (filling each gap with one value) pretends the filled values are known. Analyses then look more certain than they are: standard errors are too small and confidence intervals too narrow ([M01-22](../../../01-math/01-statistics/22-confidence-intervals/)).

**Multiple imputation** makes the uncertainty visible. It fills the gaps several times (say 20), each time drawing plausible values with random variation from a model of the data, giving 20 complete datasets. You run your analysis on each, then combine the results with **Rubin's rules**: the estimate is the average of the 20 estimates, and its variance adds the average within-dataset variance to the variance *between* the 20 results. The between part is the extra uncertainty caused by the missing data.

In Python, scikit-learn's `IterativeImputer(sample_posterior=True)` with different random seeds produces the imputations, and `statsmodels` has a `MICE` implementation for regression models. Multiple imputation assumes the data are MAR; for MNAR, the honest approach is a **sensitivity analysis**: repeat the analysis under several plausible assumptions about the missing values and report how much the conclusions change.

</details>

## Summary

- Count the gaps (`isna().sum()`), map them, and compare missing rates across groups before deciding anything.
- MCAR: unrelated to anything; MAR: explained by observed columns (fixable with group or model-based filling); MNAR: depends on the missing values themselves (not fixable from the data alone).
- Dropping can change the population; single-value filling shrinks the spread; group and KNN filling keep more structure; a missing flag keeps the information that a value was missing.
- For models, fit imputers on the training data only.

## Further reading

- pandas user guide: [Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html).
- scikit-learn user guide: [Imputation of missing values](https://scikit-learn.org/stable/modules/impute.html).
- Stef van Buuren, [*Flexible Imputation of Missing Data*](https://stefvanbuuren.name/fimd/) (2nd edition, free online), chapters 1-2.

## Navigation

← Previous: [M04-03 SQL for data science](../03-sql-data-science/) · ↑ [M04 Data Wrangling & SQL](../) · Next: [M04-05 Detecting and handling outliers](../05-detecting-handling-outliers/) →
