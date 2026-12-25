# Percentiles, quantiles, box plots, z-scores

*M01 Statistics & Probability · Part 1: Math · Lesson 6 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/06-percentiles-box-plots-z-scores/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/06-percentiles-box-plots-z-scores/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/06-percentiles-box-plots-z-scores/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/06-percentiles-box-plots-z-scores/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • calculate percentiles (cut points) and percentile ranks (positions), and handle ties<br>• read every part of a box plot, including the 1.5 × IQR whisker rule, and know what it hides<br>• standardise with z-scores, and know that this doesn't change the shape of the data<br>• compare values on different scales, and see when z-scores and percentiles disagree<br>• flag outliers with z-scores, the IQR rule and a robust z-score, and understand masking |
| **Before you start** | [Lesson 3: Range, variance, SD, IQR](../03-spread-variance-std-iqr/); [Lesson 4: Skewness](../04-skewness/) helps |
| **Time** | about 90 minutes (lesson 40, playground 20, exercises 30) |
| **Compute** | any laptop or free Google Colab, no GPU. The student and penguin data download in a second; the notebooks fall back to simulated copies if you're offline |

## The picture

![Annotated box plot of school absences: Q1 at 0, median 4, Q3 at 8, whisker end at 20, and 15 students beyond it drawn as dots.](images/anatomy-of-a-box-plot.png)

*A box plot, part by part: half of the students are inside the box, and the dots deserve a closer look.*

## Why it matters

You scored **14 out of 20** in a math exam. Good or bad? The number alone can't say: it depends on everyone else. In the data used here (395 students at two Portuguese schools), 75% of students scored lower, and a 14 is 0.78 standard deviations above the average. Those are the two standard ways of turning a raw number into a **position in a group**: the **percentile rank** and the **z-score**.

They're everywhere:
- **Growth charts, test scores and salaries** are reported as percentiles ("your baby is on the 70th percentile for weight").
- **Box plots** compare groups at a glance, and flag candidate outliers.
- **z-scores** put grams and millimetres on one scale. Standardising columns this way (scikit-learn's `StandardScaler`) is a standard step before training most models.
- **Percentiles describe performance** where averages mislead: a web service's "p95 latency" is the 95th percentile of response times.

## Intuition

```
  percentile (a VALUE)                       percentile rank (a POSITION)
  "what grade cuts off the bottom 25%?"      "what share of students scored below 14?"
       -> 8                                       -> 75% (strictly below), 82% (at or below)

  z-score = (value - mean) / SD              "how many SDs from the average?"
       14 in math -> (14 - 10.42) / 4.58 = 0.78
```

**The box plot** draws five percentile-based numbers and an outlier rule:

```
                 Q1      median     Q3
   whisker  |-----[--------|---------]---------------|      o     o   o
          lowest value    the middle half (IQR)    highest value    outliers: beyond
          inside the fence                         inside the fence  Q3 + 1.5 x IQR
```

**What z-scores do and don't do:** they shift the centre to 0 and stretch the scale so the SD is 1. They **don't** change the shape: skewed data stays exactly as skewed, and outliers stay outliers.

## Definitions

| Term | Definition |
|---|---|
| **p-th percentile** | a value with p% of the data at or below it. NumPy and pandas use the sorted position (n − 1) × p / 100 and interpolate between neighbours |
| **quartiles** | Q1, Q2 (median), Q3 = the 25th, 50th and 75th percentiles; **deciles** = every 10th percentile; **quantile** = the same idea with p as a share (0.25) |
| **percentile rank** | the share of values below a given value. With ties: strictly below, at or below, or the middle of the two |
| **ECDF** | the empirical cumulative distribution function: the share of values at or below each point. Read it up for a percentile rank, across for a percentile |
| **Tukey's fences** | Q1 − 1.5 × IQR and Q3 + 1.5 × IQR. Values beyond them are drawn as dots in a box plot |
| **z-score** | $z = (x - \bar{x}) / s$: the distance from the mean in SDs |
| **modified z-score** | $0.6745\,(x - \text{median}) / \text{MAD}$: a robust z-score (Iglewicz and Hoaglin, 1993) |

### z-scores and percentiles: when do they agree?

For **bell-shaped** data, each z-score matches a fixed percentile: z = −2 → 2.3rd, z = −1 → 15.9th, z = 0 → 50th, z = 1 → 84.1st, z = 2 → 97.7th. For skewed data or data with separate groups, this conversion fails, and the two measures can even rank values differently. A **16 in math** has a lower z-score than a **16 in Portuguese** (1.22 vs 1.27) but a higher percentile rank (91.9 vs 90.1), because 38 students with a final math grade of 0 stretch the math SD.

### Two outlier rules

| | z-score rule: \|z\| > 3 | IQR rule (Tukey) |
|---|---|---|
| uses | mean and SD | quartiles |
| robust? | **no**: outliers inflate the SD and can hide themselves (**masking**) | **yes** |
| math absences | flags 6 students | flags 15 students |
| assumes | roughly bell-shaped data | nothing in particular |

Neither rule decides whether a value is an error. They only tell you where to look.

### In NumPy, pandas and SciPy

| Task | Code |
|---|---|
| percentiles / quantiles | `np.percentile(x, [25, 50, 75])`, `s.quantile([0.25, 0.5, 0.75])` (other methods: `method="lower"`, `"nearest"`, ...) |
| percentile rank of one value | `scipy.stats.percentileofscore(x, value, kind="mean")` (`"strict"`, `"weak"`) |
| percentile rank of every value | `s.rank(pct=True)` |
| z-scores | `(s - s.mean()) / s.std()` or `scipy.stats.zscore(x, ddof=1)` |
| box plot numbers | `matplotlib.cbook.boxplot_stats(x)` |
| z-scores per group | `(s - df.groupby(g)[col].transform("mean")) / df.groupby(g)[col].transform("std")` |

<details>
<summary><strong>Optional deep dive: percentile methods, why 1.5, and standardising in machine learning</strong></summary>

### Why are there so many percentile methods?

For a continuous population the p-th percentile is a single number, but for a finite sample it falls between two data points, and statisticians have proposed at least nine ways to choose a point in between (Hyndman and Fan, 1996). NumPy's default (linear interpolation at position (n − 1)p) is "type 7" in their list, also R's default. Excel's `PERCENTILE.EXC` is type 6. For large samples they all agree; for small samples or heavily tied data (like whole-number grades) they can differ, so say which one you used.

### Why 1.5 × IQR?

For a normal (bell-shaped) distribution, Q1 and Q3 sit 0.674 SDs either side of the mean, so the IQR is 1.349 SDs and the fences sit at ±2.698 SDs. Only about **0.7%** of bell-shaped data falls beyond them. Tukey chose 1.5 as a practical rule of thumb: rare enough for normal data that a dot deserves a look. Some people use **3 × IQR** for "far out" values.

### Standardising in machine learning

- **Fit on the training data only.** Compute the mean and SD from the training set, then apply those same numbers to the validation and test sets. Using statistics from the test set leaks information about it into your model ([M07-03](../../../03-machine-learning/07-ml-foundations/03-train-validation-test-splits/)). scikit-learn's `StandardScaler().fit(train)` then `.transform(test)` does this for you.
- **Robust alternatives:** `RobustScaler` uses (x − median) / IQR, so outliers don't squash the other values. `QuantileTransformer` replaces each value with its percentile rank (optionally mapped to a bell shape).
- **Clipping (winsorising):** replace values beyond the 1st and 99th percentiles with those percentiles, to tame extreme values without deleting rows.
- **Multivariate outliers:** one combined "how far from the average" score for several columns is the **Mahalanobis distance**, a z-score that also accounts for correlations between columns ([Lesson 7](../07-covariance-correlation/)).

</details>

## Summary

- **Percentile** = a cut point (a value); **percentile rank** = a position (a share). The **ECDF** answers both. Ties (whole numbers, ratings) make both jumpy; say which convention you use.
- **Box plot**: box Q1 to Q3 with the median, whiskers to the last values within 1.5 × IQR, dots beyond. Great for comparing groups; blind to gaps, spikes, two humps and group sizes, so show the data too.
- **z-score** = (value − mean) / SD. Standardising gives mean 0 and SD 1 and **doesn't change the shape**.
- **Compare across scales** with z-scores or percentile ranks. For skewed or lumpy data prefer percentile ranks, and don't convert z to percentiles with the bell curve.
- **Outlier rules disagree** because the SD is fragile (masking). Robust rules (IQR, modified z) are safer, and none replaces looking at the data.

## Further reading

- D. Diez, M. Çetinkaya-Rundel and C. Barr, [*OpenIntro Statistics*](https://www.openintro.org/book/os/) (free textbook), Section 2.1 (percentiles, box plots) and Section 4.1 (z-scores and the normal distribution).
- J. W. Tukey (1977), *Exploratory Data Analysis*, Addison-Wesley. The origin of the box plot and the 1.5 × IQR rule.
- R. J. Hyndman and Y. Fan (1996), "Sample Quantiles in Statistical Packages", *The American Statistician* 50(4): 361–365. The nine percentile methods.
- B. Iglewicz and D. C. Hoaglin (1993), *How to Detect and Handle Outliers*, ASQC Quality Press. The modified z-score.
- P. Cortez and A. Silva (2008), "Using Data Mining to Predict Secondary School Student Performance". The source of the [UCI Student Performance data](https://archive.ics.uci.edu/dataset/320/student+performance) (CC BY 4.0).

## Navigation

← Previous: [M01-05 Kurtosis](../05-kurtosis/) · Next: [M01-07 Covariance and correlation](../07-covariance-correlation/) →
