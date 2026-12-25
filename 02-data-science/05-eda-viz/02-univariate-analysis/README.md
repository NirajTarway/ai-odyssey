# Univariate analysis

*M05 EDA & Visualization · Part 2: Data Science · Lesson 2 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/02-univariate-analysis/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/02-univariate-analysis/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/02-univariate-analysis/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/02-univariate-analysis/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • summarise a numeric column with the right statistics, including skewness and kurtosis<br>• draw **histograms** and choose the number of **bins** (Sturges, Scott, Freedman–Diaconis)<br>• draw **density curves** (KDE) and choose the **bandwidth**<br>• compare **box**, **violin** and **ECDF** plots, and see what each hides<br>• use a **log scale** for skewed data<br>• draw **bar charts** for categories, in a meaningful order |
| **Before you start** | [M05-01 EDA checklist](../01-eda-checklist-workflow/); from M01: [mean, median and mode](../../../01-math/01-statistics/02-mean-median-mode/), [spread](../../../01-math/01-statistics/03-spread-variance-std-iqr/), [skewness](../../../01-math/01-statistics/04-skewness/), [kurtosis](../../../01-math/01-statistics/05-kurtosis/) and [box plots](../../../01-math/01-statistics/06-percentiles-box-plots-z-scores/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the [Ames Housing data](https://jse.amstat.org/v19n3/decock.pdf) (De Cock, 2011): every house sold in Ames, Iowa, from 2006 to 2010, 2,930 sales, via scikit-learn's OpenML downloader (about 1 MB, cached after the first run). Without internet, a simulated stand-in replaces it, and the notebooks say so. |

## The picture

![Histogram of the years in which houses were built, with three density curves: a jagged one, the default, and one so smooth that it hides the peaks.](images/histogram-and-density.png)

*The same data with three levels of smoothing. Too little shows noise, too much hides the peaks, and the smoother curves even show houses that aren't built yet.*

## Why it matters

Before asking how variables relate, look at each one on its own: its centre, spread, shape, gaps and oddities. It's also where charts most easily mislead. The same column of build years looks like a smooth ramp with 5 bins, three building waves with 20, and a row of spikes at round years with 140. A box plot of it shows none of these.

## Intuition

Every univariate chart has a **smoothing setting**: the number of bins in a histogram, the bandwidth of a density curve, the five numbers of a box plot. Too little smoothing shows noise; too much hides real structure. Try several settings, and say which one you used. For categories, the setting is the **order** of the bars.

## Which chart for which variable

| Variable | Chart | Watch out for |
|---|---|---|
| numeric, many values | histogram, KDE, ECDF | bins and bandwidth; a log scale for skewed data |
| numeric, few values (bedrooms, month) | a bar per value | histograms and KDEs invent values between whole numbers |
| comparing shapes | box or violin plot | boxes hide several peaks |
| category | bar chart | order: natural for ratings, by count otherwise; top N plus "other" |

## Results from the lesson

| Variable | Finding |
|---|---|
| sale price | mean 180,796 dollars, median 160,000; skewness 1.74; on a log scale, almost symmetric (skewness −0.02) |
| lot area | skewness 12.8, kurtosis 265 (the largest lot is 215,245 sq ft); the log scale makes it readable |
| bins | Sturges 13, Scott 39, Freedman–Diaconis 64 bins for sale price |
| year built | three building waves (1920s, 1960s, early 2000s), visible in a histogram, KDE, violin and ECDF but not in a box plot |
| heaping | 32% of houses built before 1950 have a year ending in 0, against 10% if years were exact |
| categories | overall quality is a near-symmetric hump in its natural order; North Ames has 15% of sales; June has five times as many sales as December |

## The playground

| Section | What you do |
|---|---|
| The bin slider | slide from 3 to 140 bins and watch building waves and heaping appear (works without a kernel) |
| The bandwidth slider | slide a KDE's bandwidth and count the peaks (works without a kernel) |
| Histogram and KDE explorer | any column, bins, bandwidth and log scale, with summary statistics |
| Four views | histogram, box, violin and ECDF side by side for four columns (works without a kernel) |
| Ordering bars | alphabetical, by count or natural order (works without a kernel) |

<details>
<summary><b>Deep dive: where the bin rules come from</b></summary>

**Sturges' rule** (1926), 1 + log₂ n bins, assumes the data look like a binomial distribution: it was designed for small, roughly normal samples, and it grows very slowly with n (13 bins for 2,930 houses, 21 for a million). **Scott's rule** (1979) picks the bin *width* that minimises the average squared error between the histogram and the true density, assuming the data are normal: 3.5 · SD / n^(1/3). **Freedman–Diaconis** (1981) replaces the SD with the IQR, 2 · IQR / n^(1/3), so a few extreme values can't widen the bins. All three shrink the bin width as n^(−1/3): with more data, a histogram can afford to show more detail. The same trade-off, called **bias–variance**, sets a KDE's bandwidth (Scott's KDE rule scales as n^(−1/5)), and it returns throughout machine learning.

</details>

## Summary

- Summarise skewed columns with the median and IQR, and report skewness and kurtosis.
- Bins and bandwidth change what a chart shows: try several, and start from Freedman–Diaconis or Scott.
- Box plots hide several peaks; check with a histogram, violin or ECDF.
- Use a log scale for right-skewed, positive data.
- Fine bins can reveal **heaping**: values rounded by whoever recorded them.
- Order bars by their natural order for ratings, by count otherwise, and group rare categories.

## Further reading

- Claus O. Wilke, [*Fundamentals of Data Visualization*](https://clauswilke.com/dataviz/), chapters 7 and 8 (distributions).
- Dean De Cock, [Ames, Iowa: Alternative to the Boston Housing Data](https://jse.amstat.org/v19n3/decock.pdf), *Journal of Statistics Education* (2011).
- [NumPy `histogram_bin_edges`](https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html), with every bin rule and its formula.

## Navigation

← Previous: [M05-01 An EDA checklist and workflow](../01-eda-checklist-workflow/) · ↑ [M05 EDA & Visualization](../) · Next: [M05-03 Bivariate and multivariate analysis](../03-bivariate-multivariate-analysis/) →
