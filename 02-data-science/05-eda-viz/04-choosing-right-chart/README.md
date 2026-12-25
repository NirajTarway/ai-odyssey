# Choosing the right chart

*M05 EDA & Visualization · Part 2: Data Science · Lesson 4 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/04-choosing-right-chart/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/04-choosing-right-chart/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/04-choosing-right-chart/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/04-choosing-right-chart/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • map five kinds of question (**comparison, distribution, relationship, composition, trend**) to charts<br>• explain why position and length beat angle, area and colour (the **ranking of visual channels**)<br>• spot and fix a misleading chart of each kind: truncated bars, a bar of the mean, a linear axis for skewed data, pies compared side by side, a rainbow of lines<br>• use dumbbell charts, dot plots, 100% stacked bars and treemaps |
| **Before you start** | [M05-02 Univariate analysis](../02-univariate-analysis/), [M05-03 Bivariate and multivariate analysis](../03-bivariate-multivariate-analysis/) and the [basic charts of M00-06](../../../00-foundations/00-python/06-plotting/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Gapminder](https://www.gapminder.org/data/): life expectancy, GDP per capita and population for 142 countries, every five years from 1952 to 2007 (1,704 rows, bundled with Plotly, so it works offline) |

## The picture

![The populations of five countries as a pie and as bars. In the pie the slices look equal; the bars show that Vietnam is the largest and Turkey the smallest.](images/pie-or-bars.png)

*Which country is the largest? Try the pie first, then the bars.*

## Why it matters

A chart is an answer to a question. The same numbers drawn as a pie, a bar chart or a line can make a pattern obvious or hide it completely, and a badly chosen chart misleads even when every number in it is correct. In this lesson, a bar chart that starts at 45 makes Nigeria's life expectancy look like a twentieth of Japan's, and 142 coloured lines hide a 19-year collapse in Zimbabwe that a single highlighted line makes obvious.

## Intuition

Write the question first, as a sentence. Its type (compare, spread, relate, split, change) narrows the chart to two or three options; the number of groups and the reader narrow it further. Then put the most important comparison where the eye is most accurate: **positions and lengths** on a common scale.

## Question to chart

| Question | Good charts | Avoid |
|---|---|---|
| **comparison** | sorted bars from zero, dot plot, dumbbell for two times | unsorted bars, truncated bars, 3D bars |
| **distribution** | histogram, box, violin, strip | a bar of the mean |
| **relationship** | scatter (log axes for skewed data), bubble, heatmap | two lines on two y axes |
| **composition** | 100% stacked bars, treemap; a pie for 2-3 parts | many-slice pies, pies compared side by side |
| **trend** | line chart, highlight in grey context, small multiples | bars for long series, a rainbow of lines |

## Results from the lesson

| Chart | Finding |
|---|---|
| pie vs bars | Vietnam, Germany and Egypt (85, 82, 80 million) look identical as slices; bars show the order |
| comparison | life expectancy in the 15 most populous countries: Japan 82.6 to Nigeria 46.9 years |
| dumbbell | Asia's median life expectancy rose by 27.5 years from 1952 to 2007, Africa's by 14.1 |
| distribution | African countries span 39.6 to 76.4 years; all of Europe fits between 71.8 and 81.8 |
| relationship | life expectancy correlates 0.68 with GDP per capita, 0.81 with its logarithm |
| composition | Asia's share of world population 58% → 61%, Africa's 10% → 15%, Europe's 17% → 9% |
| trend | 21 countries had a lower life expectancy in 2007 than in 1987, most in southern Africa (Zimbabwe −18.9 years) |

## The playground

| Section | What you do |
|---|---|
| The chart chooser | pick a question, a variable and a year: the recommended chart is drawn, with why and what to avoid |
| Read the pie | rank six countries from a pie, then from bars (works without a kernel) |
| Grey context, one story | highlight one of 15 countries among 142 lines (works without a kernel) |
| Wealth and health, animated | play the Gapminder bubble chart from 1952 to 2007, on a log or linear axis (works without a kernel) |
| Treemap | drill down into world population by continent and country, 1952 or 2007 (works without a kernel) |

<details>
<summary><b>Deep dive: the ranking of visual channels</b></summary>

William Cleveland and Robert McGill (1984) asked people to judge which of two marked values was larger, and by how much, across different encodings. Errors were smallest for **position on a common scale**, then position on unaligned scales, then **length**, then **angle and slope**, then **area**, then **volume, curvature and colour**. Jeffrey Heer and Michael Bostock repeated the experiments online in 2010 with the same ordering. The reasons are partly perceptual: we judge areas by roughly the 0.7th power of their true size (so big bubbles look smaller than they are), and angles near 90° and 180° are judged better than others. That's why a bar chart beats a pie for precise comparisons, why bubble sizes must scale by area, and why colour should carry categories or a rough level, not exact values.

</details>

## Summary

- Name the question (comparison, distribution, relationship, composition, trend), then choose the chart.
- Encode the key comparison as position or length.
- Bars start at zero; dots needn't. Sort bars by value.
- Show distributions, not just means. Use log axes for data spanning orders of magnitude.
- Pies only for two or three parts; treemaps for exploring hierarchies.
- For many series, grey context and a highlighted story.

## Further reading

- William S. Cleveland and Robert McGill, [Graphical Perception](https://www.jstor.org/stable/2288400), *Journal of the American Statistical Association* (1984).
- Claus O. Wilke, [*Fundamentals of Data Visualization*](https://clauswilke.com/dataviz/), chapter 5 ("Directory of visualizations").
- The [Financial Times Visual Vocabulary](https://github.com/Financial-Times/chart-doctor) (in the chart-doctor repository), a poster mapping questions to charts.
- Hans Rosling's talk [The best stats you've ever seen](https://www.ted.com/talks/hans_rosling_the_best_stats_you_ve_ever_seen) (2006), the bubble chart in motion.

## Navigation

← Previous: [M05-03 Bivariate and multivariate analysis](../03-bivariate-multivariate-analysis/) · ↑ [M05 EDA & Visualization](../) · Next: [M05-05 Visualization best practices](../05-visualization-best-practices/) →
