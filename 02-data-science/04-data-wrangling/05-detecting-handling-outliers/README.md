# Detecting and handling outliers

*M04 Data Wrangling & SQL · Part 2: Data Science · Lesson 5 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/05-detecting-handling-outliers/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/05-detecting-handling-outliers/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/05-detecting-handling-outliers/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/05-detecting-handling-outliers/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • spot unusual values with summaries and box plots<br>• flag them with the **IQR rule**, the **z-score** and the **robust z-score**, and know where each fails<br>• tell **errors**, **different populations** and **genuine extremes** apart<br>• find **multivariate** outliers with a robust Mahalanobis distance<br>• fix, remove, cap, transform or keep, and report what you did |
| **Before you start** | [M04-04 Missing values](../04-handling-missing-values/) and [M01-06 Percentiles, box plots and z-scores](../../../01-math/01-statistics/06-percentiles-box-plots-z-scores/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) (20,640 block groups, 1990 US census; Pace and Barry, 1997) via scikit-learn, and a small **simulated** salary table with three executives and three planted data-entry errors. Without internet, a simulated stand-in replaces the housing data, and the notebooks say so. |

## The picture

![Scatter plot of income and house value in California: most districts follow a rising trend, and a flat row of points sits at exactly 5, the cap.](images/capped-values.png)

*Some points stand out because they're rare, others because something happened to the data. The flat line at the top is a cap, not real prices.*

## Why it matters

One wrong value can move an average, flatten a trend or dominate a model; one deleted genuine value can hide the most important case in the data. In California Housing, a few hundred unusual block groups flatten the link between rooms and house value from a slope of 0.26 to 0.07. In the salary table, every statistical rule misses the two errors at the low end. Detecting outliers is statistics; deciding what they are needs context.

## Intuition

An outlier is a value far from the rest, nothing more. Ask what story explains it: **a mistake** (a monthly salary in an annual column), **something that doesn't belong** (a prison counted as a neighbourhood), or **a real extreme** (the CEO). Mistakes get fixed or set to missing; things that don't belong get separated; real extremes stay, handled with methods they can't dominate.

## The three rules

| Rule | Flags | Strength | Weakness |
|---|---|---|---|
| IQR (Tukey) | beyond Q1 − 1.5·IQR or Q3 + 1.5·IQR | no shape assumption; same as box-plot whiskers | flags the whole long tail of skewed data |
| z-score | \|x − mean\| / sd > 3 | simple | **masking**: big outliers inflate the sd and hide smaller ones |
| robust z | 0.6745·\|x − median\| / MAD > 3.5 | outliers can't distort the median or MAD | assumes a roughly symmetric centre |

None of them knows what's *possible*: add **domain rules** (a salary below 15,000 is impossible here).

## Results from the lesson

| Question | Answer |
|---|---|
| salaries: which errors do the rules catch? | the extra zero (632,000), yes; the monthly salary (3,800) and the −1 code, **no** |
| masking | the z-score misses the 235,000 executive; the robust z catches all three executives |
| California Housing extremes | 1,243 people per household (block groups with large prisons); 142 rooms per household (Lake Tahoe holiday homes) |
| capped values | **965** block groups at exactly 5.00001 (500,001 dollars): censored, not outliers |
| multivariate | 207 unusual combinations (top 1%); **10** look ordinary on every single variable |
| rooms vs value, slope | raw **0.07**; capped at 1st/99th percentiles **0.26**; IQR outliers removed **0.31** |

## The playground

| Section | What you do |
|---|---|
| Threshold slider | IQR multiplier or z threshold; flagged points on a box plot and scatter (works without a kernel) |
| Rule explorer | any column, rule and threshold, raw or log |
| Outliers in 3D | rotate a 3D scatter of the robust Mahalanobis outliers (works without a kernel) |
| Treat the salaries | fix, cap, log or split, and watch mean, median and spread |
| Treatments and a trend line | how each treatment changes a fitted line (works without a kernel) |

<details>
<summary><b>Deep dive: why the median and MAD resist outliers</b></summary>

The **breakdown point** of a statistic is the share of the data you'd have to replace with arbitrary values to send it anywhere you like. For the mean it's 0%: one value of a billion moves the mean as far as you want. For the median it's 50%: you'd have to corrupt half the data. The same holds for spread: the standard deviation breaks with one value, the **MAD** (median absolute deviation) only at 50%.

The constant 0.6745 in the robust z-score makes MAD comparable to the standard deviation: for normal data, MAD ≈ 0.6745 × sd, so `0.6745 × (x − median) / MAD` behaves like an ordinary z-score when there are no outliers (Iglewicz and Hoaglin suggest flagging beyond 3.5).

`MinCovDet` (minimum covariance determinant) does the same for several variables at once: it finds the half of the data whose covariance is tightest, and estimates the centre and the covariance from those points only. Mahalanobis distances measured from that robust fit expose points that ordinary estimates, pulled towards the outliers, would hide.

</details>

## Summary

- Outliers are far from the rest; context decides whether they are errors, another population, or genuine.
- IQR, z and robust z flag different things; use log scales for skewed data, robust statistics against masking, and domain rules for impossible values.
- Look at combinations too: robust Mahalanobis distance finds points that no single-variable rule sees.
- Fix errors, separate other populations, keep genuine extremes with robust methods, or cap/transform them for models. Decide the rule in advance and report it.

## Further reading

- John W. Tukey, *Exploratory Data Analysis* (1977): the origin of the box plot and the 1.5 × IQR rule.
- Boris Iglewicz and David Hoaglin, *How to Detect and Handle Outliers* (ASQC, 1993): the robust z-score.
- scikit-learn user guide: [Novelty and outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html).

## Navigation

← Previous: [M04-04 Handling missing values](../04-handling-missing-values/) · ↑ [M04 Data Wrangling & SQL](../) · Next: [M04-06 Fixing types, duplicates, strings and dates](../06-types-duplicates-strings-dates/) →
