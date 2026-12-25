# Covariance and correlation

*M01 Statistics & Probability · Part 1: Math · Lesson 7 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/07-covariance-correlation/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/07-covariance-correlation/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/07-covariance-correlation/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/07-covariance-correlation/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • compute covariance from scratch, and see why its size depends on the units<br>• compute the Pearson correlation r (−1 to +1, no units) and read a correlation matrix<br>• compute Spearman's correlation on ranks, and know when Pearson and Spearman disagree<br>• spot what a correlation hides: curves, outliers, slope, restricted ranges (Anscombe's quartet)<br>• explain why correlation is not causation, with a real example of a confounder |
| **Before you start** | [Lesson 3: Range, variance, SD, IQR](../03-spread-variance-std-iqr/); [Lesson 6: z-scores](../06-percentiles-box-plots-z-scores/) |
| **Time** | about 90 minutes (lesson 40, playground 20, exercises 30) |
| **Compute** | any laptop or free Google Colab, no GPU. California Housing downloads once (about 400 KB) through scikit-learn; the notebooks fall back to simulated copies if you're offline |

## The picture

![Eight scatter plots with correlations −1, −0.8, −0.4, 0, 0.2, 0.5, 0.8 and 0.95: the closer to −1 or 1, the tighter the points follow a line.](images/what-r-looks-like.png)

*Train your eye: what each value of the correlation r looks like.*

## Why it matters

Every lesson so far looked at **one column at a time**. Most interesting questions are about **two**: do richer districts have pricier houses? Do students who miss class get lower grades? Covariance and correlation measure how two columns **move together**.

They're everywhere:
- **The correlation matrix** is the first thing many data scientists compute on a new dataset: which inputs go with the target, and which inputs repeat each other.
- **The covariance matrix** drives PCA (finding the main directions of variation), the Mahalanobis distance (anomaly detection) and portfolio risk in finance.
- **Misread correlations** drive bad decisions: "X goes with Y, so changing X will change Y" is one of the most common mistakes in data analysis.

## Intuition

Split a scatter plot at the two means. Points in the top-right and bottom-left quadrants (both above or both below average) push the covariance **up**; points in the other two quadrants push it **down**.

```
            y
            |    -        |    +           mostly + quadrants: positive relationship
            | (x below,   | (both above)       covariance > 0, r > 0
            |  y above)   |
   mean y --+-------------+-------------
            |    +        |    -           mostly - quadrants: negative relationship
            | (both below)| (x above,          covariance < 0, r < 0
            |             |  y below)
            +-------------+------------- x
                        mean x
```

**Correlation** is the same idea with both columns first turned into z-scores, so the units disappear and the result always lies between −1 and +1. For the penguins in the lesson, flipper length and body mass have a covariance of 9,824 (in mm × g) or 0.98 (in cm × kg), but r = 0.871 in any units.

## Definitions

| Term | Definition |
|---|---|
| **covariance** | $\text{cov}(x, y) = \frac{1}{n-1}\sum (x_i - \bar{x})(y_i - \bar{y})$: the average product of the two deviations. Its sign says rising or falling; its size depends on the units. cov(x, x) = var(x) |
| **Pearson correlation r** | $r = \text{cov}(x, y) / (s_x s_y)$, the covariance of the z-scores. From −1 (perfect falling line) through 0 (no straight-line trend) to +1 (perfect rising line) |
| **Spearman correlation ρ** | Pearson's r computed on the **ranks** of the values. Measures **monotonic** relationships (always rising or always falling, straight or curved). Robust to outliers; suits ordinal data |
| **correlation matrix** | the correlation of every pair of columns in one table: symmetric, with 1s on the diagonal |
| **confounder** | a third variable that drives both columns and creates (or hides, or reverses) a correlation between them |
| **r²** | for a straight-line fit, the share of the variation in y explained by x |

### Pearson or Spearman?

| | Pearson r | Spearman ρ |
|---|---|---|
| measures | straight-line relationships | monotonic relationships (straight or curved) |
| uses | the values (means and SDs) | only the order (ranks) |
| outliers | can dominate it | barely affect it |
| suits | roughly bell-shaped numeric data | skewed data, outliers, ordinal data (ratings, grades) |
| California Housing: rooms & bedrooms | **0.85** (driven by a few extreme districts) | **0.08** |

When the two disagree a lot, look at the scatter plot: there are outliers or a curve.

### What a correlation can't tell you

- **Curves**: y = x² over a symmetric range has r = 0, although y depends perfectly on x.
- **The slope**: r says how tightly the points hug a line, not how steep it is.
- **What happens outside your range**: among California districts with median incomes between 30,000 and 40,000 dollars, income and house value have r = 0.14, compared with 0.69 overall (restriction of range).
- **The cause**: latitude is negatively correlated with house value (−0.14), but moving a house north won't make it cheaper. Penguin bill length and depth are negatively correlated overall (−0.24) but positively within every species (+0.39 to +0.65): species is a confounder (Simpson's paradox, [Lesson 8](../08-correlation-vs-causation/)).
- **Anything at all, without a plot**: Anscombe's quartet has four datasets with the same means, SDs, r (0.82) and best-fit line, and completely different pictures.

### In NumPy, pandas and SciPy

| Task | Code |
|---|---|
| covariance | `np.cov(x, y)[0, 1]`, `s1.cov(s2)`, `df.cov()` |
| Pearson r | `np.corrcoef(x, y)[0, 1]`, `s1.corr(s2)`, `df.corr()`, `scipy.stats.pearsonr(x, y)` |
| Spearman | `s1.corr(s2, method="spearman")`, `df.corr(method="spearman")`, `scipy.stats.spearmanr(x, y)` |
| ranks | `scipy.stats.rankdata(x)` (ties get their average rank), `s.rank()` |
| heatmap | `sns.heatmap(df.corr(), annot=True, cmap="RdBu_r", vmin=-1, vmax=1)`, `px.imshow(df.corr(), text_auto=".2f")` |

<details>
<summary><strong>Optional deep dive: why r is between −1 and 1, Kendall's tau, and the covariance matrix</strong></summary>

### Why can't r go beyond ±1?

Write the deviations of each column as a long list (a **vector**): $a_i = x_i - \bar{x}$ and $b_i = y_i - \bar{y}$. Then

$$r = \frac{\sum a_i b_i}{\sqrt{\sum a_i^2}\,\sqrt{\sum b_i^2}}$$

which is exactly the formula for the **cosine of the angle** between the two vectors (you'll meet it in [M02 Linear algebra](../../02-linear-algebra/)). A cosine is always between −1 and 1. r = 1 means the vectors point the same way (the deviations are proportional), r = 0 means they're at right angles, r = −1 means they point in opposite directions. The same "cosine similarity" compares word embeddings in language models.

### Kendall's tau

A third common correlation, also rank-based. For every pair of points, ask: do x and y move in the same direction (**concordant**) or opposite directions (**discordant**)? Without ties, Kendall's τ = (concordant − discordant) / number of pairs: the probability that a random pair agrees minus the probability that it disagrees. `scipy.stats.kendalltau(x, y)` or `df.corr(method="kendall")` (both adjust for ties).

### The covariance matrix

For several columns, the **covariance matrix** holds every pair's covariance, with the variances on the diagonal. It describes the shape of the whole point cloud: how wide it is in each direction and how it's tilted.
- **PCA** finds the directions in which the cloud is widest (the eigenvectors of the covariance matrix, [M09-04](../../../03-machine-learning/09-unsupervised/04-pca-t-sne-umap/)).
- **The Mahalanobis distance** measures how far a point is from the centre in units of this shape: a "z-score in several dimensions" that accounts for correlated columns ([M09-05](../../../03-machine-learning/09-unsupervised/05-anomaly-detection/)).
- **The correlation matrix** is the covariance matrix of the z-scores.

### Is a correlation "real"?

With few data points, a sizeable r can appear by chance. `scipy.stats.pearsonr` returns a **p-value** that measures this; you'll learn to read it in [Lesson 23](../23-hypothesis-testing-fundamentals/). With 20,000 rows, even r = 0.02 can be "statistically significant" while being far too weak to matter. Look at the size of r, not only the p-value.

</details>

## Summary

- **Covariance** = the average product of deviations from the two means. Its sign is meaningful; its size depends on the units.
- **Pearson r** = covariance ÷ (s_x × s_y) = the covariance of z-scores. From −1 to +1, no units; measures straight-line relationships.
- **Spearman** = Pearson on ranks: monotonic relationships, robust to outliers, right for ordinal data. A big gap between the two means: look closer.
- **Correlation misses** curves, slopes and what's outside your range. **Always plot** (Anscombe's quartet).
- **Correlation is not causation**: confounders can create, hide or reverse a correlation.

## Further reading

- D. Diez, M. Çetinkaya-Rundel and C. Barr, [*OpenIntro Statistics*](https://www.openintro.org/book/os/) (free textbook), Section 8.1 (correlation, and fitting a line by eye).
- F. J. Anscombe (1973), "Graphs in Statistical Analysis", *The American Statistician* 27(1): 17–21. The quartet.
- J. Matejka and G. Fitzmaurice (2017), "Same Stats, Different Graphs", *CHI 2017*. The Datasaurus Dozen: Anscombe's idea taken to the extreme.
- T. Vigen, [*Spurious Correlations*](https://www.tylervigen.com/spurious-correlations). Real data series that correlate by pure coincidence.
- R. K. Pace and R. Barry (1997), "Sparse Spatial Autoregressions", *Statistics & Probability Letters* 33(3): 291–297. The source of the California Housing data ([scikit-learn documentation](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)).

## Navigation

← Previous: [M01-06 Percentiles, box plots, z-scores](../06-percentiles-box-plots-z-scores/) · Next: [M01-08 Correlation vs causation](../08-correlation-vs-causation/) →
