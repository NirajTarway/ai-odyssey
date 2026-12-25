# Bivariate and multivariate analysis

*M05 EDA & Visualization · Part 2: Data Science · Lesson 3 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/03-bivariate-multivariate-analysis/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/03-bivariate-multivariate-analysis/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/03-bivariate-multivariate-analysis/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/03-bivariate-multivariate-analysis/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • pick the chart and the summary number for each kind of pair: numeric–numeric, numeric–categorical, categorical–categorical<br>• use scatter plots, hexbins, **Pearson** and **Spearman** correlations and a correlation heatmap<br>• compare groups with grouped box plots and the **correlation ratio η**<br>• read crosstabs and heatmaps, normalised by rows or columns, with **Cramér's V**<br>• scan many pairs with a **pair plot**<br>• add variables with colour, size and facets, and spot a **confounder** |
| **Before you start** | [M05-02 Univariate analysis](../02-univariate-analysis/); from M01: [covariance and correlation](../../../01-math/01-statistics/07-covariance-correlation/) and [correlation vs causation](../../../01-math/01-statistics/08-correlation-vs-causation/) |
| **Time** | about 90 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the [Ames Housing data](https://jse.amstat.org/v19n3/decock.pdf) (2,930 house sales, 14 columns, via scikit-learn's OpenML downloader) and [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) (342 measured penguins). Without internet, simulated stand-ins replace both, and the notebooks say so. |

## The picture

![Pair plot of four penguin measurements coloured by species: several of the pairs separate the three species clearly.](images/every-pair.png)

*Four measurements, every pair at once. Which two would you choose to tell the species apart?*

## Why it matters

Most questions about data are about relationships: do bigger houses cost more, which neighbourhoods are expensive, which species live where? Looking at two or more variables at once answers them, and is also where the most tempting wrong conclusions come from. In Ames, houses without central air sell for 68,000 dollars less, but they're mostly old houses; newer houses sell for more, but they're also better built. A third variable can create, shrink or even reverse a relationship.

## Intuition

Match the chart to the pair: **points** for two numbers, **boxes** for a number across groups, a **table of counts** for two categories. Summarise with one number (r or ρ, η, Cramér's V), then always look at the chart behind it. When a relationship matters, ask what else differs between the groups, and compare like with like.

## Which chart, which number

| Pair | Charts | One number |
|---|---|---|
| numeric – numeric | scatter; hexbin for many points; binned-median line | Pearson's r (lines), Spearman's ρ (any monotonic trend) |
| numeric – categorical | grouped box, violin or strip plots, sorted, with n | correlation ratio η (η² = share of variance between groups) |
| categorical – categorical | crosstab, heatmap, 100% stacked bars | Cramér's V |
| three or more variables | colour, size, facets, pair plot, 3D (for exploring) | correlations within groups |

## Results from the lesson

| Question | Finding |
|---|---|
| size and price | r = 0.71, ρ = 0.72; the three huge, cheap houses are partial sales of unfinished houses |
| Pearson vs Spearman | lot area 0.27 vs 0.43 (extreme lots); year built 0.56 vs 0.68 (a curve: prices flat before 1950, rising steeply after) |
| quality and price | medians from 50,000 to 452,000 dollars; η = 0.84, so 70% of the variation in price lies between quality levels |
| neighbourhoods | Meadow Village (median 88,000) to Stone Brook (319,000); Green Hills has 2 sales |
| species and island | Gentoo only on Biscoe, Chinstrap only on Dream; Cramér's V = 0.66 |
| central air | missing in a quarter to a third of pre-1950 houses; within old houses the price gap halves (32,000 dollars) |
| Simpson's paradox | penguin bill length vs depth: r = −0.24 overall, +0.39 to +0.65 within each species |

## The playground

| Section | What you do |
|---|---|
| A 3D scatter you build | choose the x, y, z and colour variables for the penguins, then rotate (works without a kernel) |
| Pearson or Spearman? | switch a correlation heatmap between the two and their difference (works without a kernel) |
| Scatter explorer | any two numeric columns, log scales, colour by a category, scatter or hexbin |
| Price by group | box plots for eight grouping columns, with η and a log-price switch (works without a kernel) |
| Crosstab explorer | any two categorical columns as counts, row shares or column shares, with Cramér's V |

<details>
<summary><b>Deep dive: η, Cramér's V and where they come from</b></summary>

The **correlation ratio** η (Karl Pearson, 1903) compares the spread of the group means with the total spread: η² = (sum over groups of nₖ · (meanₖ − overall mean)²) / (sum of (yᵢ − overall mean)²). That's exactly the R² of a model that predicts each value by its group mean, the quantity behind one-way ANOVA. If you code the groups as numbers, η² is never smaller than the squared Pearson correlation, because group means can follow any pattern, not just a line.

**Cramér's V** (Harald Cramér, 1946) rescales the chi-square statistic of a crosstab: V = √(χ² / (n · (min(rows, columns) − 1))). Dividing by n removes the effect of sample size (χ² grows with n even when the association doesn't), and dividing by min(rows, columns) − 1 makes the maximum 1. Both measures, like any correlation, describe association in this data, not cause, and both are biased upwards in small samples with many groups.

</details>

## Summary

- Choose the chart and the summary number by the pair's types.
- Spearman's ρ handles curves and outliers; Pearson's r measures straight lines. When they disagree, plot.
- Use transparency or hexbins when points overlap.
- Sort groups by their median or natural order, show their sizes, and distrust tiny groups.
- Normalise crosstabs in the direction that answers your question.
- Colour, size and facets add variables and reveal confounders and Simpson's paradox. Compare like with like before reading a relationship as a cause.

## Further reading

- Claus O. Wilke, [*Fundamentals of Data Visualization*](https://clauswilke.com/dataviz/), chapters 12 (associations) and 21 (multi-panel figures).
- Hadley Wickham, Mine Çetinkaya-Rundel and Garrett Grolemund, [*R for Data Science* (2e)](https://r4ds.hadley.nz/eda), chapter 10 on EDA (the ideas carry over to Python).
- [seaborn's guide to visualising statistical relationships](https://seaborn.pydata.org/tutorial/relational.html).

## Navigation

← Previous: [M05-02 Univariate analysis](../02-univariate-analysis/) · ↑ [M05 EDA & Visualization](../) · Next: [M05-04 Choosing the right chart](../04-choosing-right-chart/) →
