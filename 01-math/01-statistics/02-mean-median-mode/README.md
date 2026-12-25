# Mean, median, mode

*M01 Statistics & Probability · Part 1: Math · Lesson 2 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/02-mean-median-mode/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/02-mean-median-mode/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/02-mean-median-mode/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/02-mean-median-mode/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • calculate the mean, median and mode from scratch and with pandas<br>• see why one outlier can drag the mean anywhere but barely moves the median<br>• read the shape of the data from the order of the three<br>• choose the right one for each type of data and each question<br>• use weighted means, and avoid the "average of averages" trap<br>• explain why the mean and median are the baseline guesses of machine learning |
| **Before you start** | [Lesson 1: Types of data](../01-types-of-data/), plus Python basics and [pandas](../../../00-foundations/00-python/05-pandas-essentials/) from Part 0 |
| **Time** | about 80–90 minutes (lesson 35, playground 20, exercises 30) |
| **Compute** | any laptop or free Google Colab, no GPU. All data (tips, Gapminder, iris) is bundled with Plotly, so everything works offline |

## The picture

![Two dot plots of salaries. With 9 employees, the mean is 51 and the median 48 thousand dollars. With one billionaire added, the mean jumps to about 10 million while the median moves to 50 thousand.](images/one-billionaire.png)

*One extreme value drags the mean to 10 million dollars. The median barely notices.*

## Why it matters

Nine people work at a small company, earning between \$38k and \$70k. Their average salary is about \$51k. Then a billionaire, earning \$100 million this year, joins the group. Now the **average** salary is about **\$10 million**, and 9 of the 10 people earn less than 1% of it. The **median**, meanwhile, moved from \$48k to \$50k.

"Average" can mean three different things, and they answer different questions:
- the **mean**: what would each get if everything were shared equally?
- the **median**: what's the middle value, with half below and half above?
- the **mode**: what's the most common value?

Choosing the wrong one is one of the most common ways that statistics mislead, from "average" incomes to "average" house prices. And the choice matters well beyond reports: the mean and the median are exactly what a machine learning model predicts when it knows nothing else, and the loss functions MSE and MAE are built on them.

## Intuition

| | Picture | Pulled by outliers? |
|---|---|---|
| **Mean** | the **balance point**: put every value as a weight on a ruler; the mean is where it balances | **yes, strongly**: a far-away value has a long lever |
| **Median** | the **middle of the queue**: line everyone up by size; take the person in the middle | **hardly**: only the order matters, not how far away the ends are |
| **Mode** | the **most popular**: count the votes for each value | no, but it can jump around, and for measured data it depends on how you group the values |

**The order of the three gives away the shape** of the data:

```
  long tail to the right            symmetric            long tail to the left
  (incomes, bills, prices)                               (life expectancy in 2007)

    █                                  █                                   █
    ██                                ███                                 ██
    ███                              █████                               ███
    █████                           ███████                            █████
    ████████▄▄▁▁▁                 ▁▄███████▄▁                     ▁▁▁▄▄████████
    ↑  ↑   ↑                           ↑                               ↑   ↑  ↑
  mode median mean               all three together                 mean median mode
```

The mean always sits furthest out towards the tail. With real data: restaurant bills have mode about \$15.60 < median \$17.80 < mean \$19.79; world life expectancy in 2007 has mean 67.0 < median 71.9 < mode about 75.3 years.

## Definitions

For values $x_1, x_2, \dots, x_n$:

| | Formula | In words |
|---|---|---|
| **Mean** | $\bar{x} = \dfrac{1}{n}\sum_{i=1}^{n} x_i$ | add them up, divide by how many |
| **Median** | the middle value of the sorted list; with an even count, the average of the two middle values | half the values are below it, half above |
| **Mode** | the most frequent value (there can be several) | the value with the most "votes" |
| **Weighted mean** | $\bar{x}_w = \dfrac{\sum w_i x_i}{\sum w_i}$ | each value counts as much as its weight |
| **Trimmed mean** | the mean after dropping a fixed share (say 10%) from each end | a compromise between mean and median |

**A small example:** 3, 7, 7, 2, 9. Mean = 28 / 5 = **5.6**. Sorted: 2, 3, **7**, 7, 9, so the median is **7**. The mode is **7** (twice). Add a 1 and the median becomes (3 + 7) / 2 = **5**.

### Which one to use

| Situation | Use |
|---|---|
| **nominal** labels (species, colour, day) | **mode**: the only one that works |
| **ordinal** labels (ratings, sizes) | **median** (and the counts of each level) |
| symmetric numbers, no wild outliers | **mean** (the three agree anyway) |
| long tails or outliers (incomes, house prices, waiting times) | **median** |
| when the **total** matters (budgets, revenue, energy) | **mean**: mean × count = total |
| small counts (people per table, children per family) | mode or median for "typical"; mean for totals |

When the mean and median differ a lot, **report both**: the gap itself tells the reader the data is skewed.

### The average-of-averages trap

In 2007, the plain mean of life expectancy over 142 countries was **67.0** years (the average *country*); weighted by population it was **68.9** (the average *person*). The mean of the five continent means is **71.5**, which is right for neither question: Oceania's 2 countries count as much as Africa's 52. When groups differ in size, use a **weighted** mean.

### In pandas, NumPy and Python

| Task | Code |
|---|---|
| mean, median | `s.mean()`, `s.median()` (or `np.mean`, `np.median`) |
| all modes (ties!) | `s.mode()` or `statistics.multimode(values)`. NumPy has no mode |
| weighted mean | `np.average(values, weights=w)` |
| trimmed mean | `scipy.stats.trim_mean(values, 0.10)` |
| per group | `df.groupby("group")["column"].agg(["mean", "median"])` |
| missing values | pandas **skips** `NaN` silently; NumPy returns `nan`. Check with `s.isna().sum()` |

<details>
<summary><strong>Optional deep dive: best guesses, breakdown points, and other means</strong></summary>

### Why the mean minimises squared error

Suppose you predict every value with one number $c$. The total squared error is $\sum (x_i - c)^2$. Expanding around the mean $\bar{x}$:

$$\sum (x_i - c)^2 = \sum (x_i - \bar{x})^2 + n(\bar{x} - c)^2$$

(the cross term $2(\bar{x} - c)\sum(x_i - \bar{x})$ vanishes, because the deviations from the mean always add up to zero). The first part doesn't depend on $c$, and the second is zero only when $c = \bar{x}$. So **the mean is the single best guess under squared error**, and the smallest possible average squared error is the variance (next lesson).

### Why the median minimises absolute error

Take any guess $c$ with more values above it than below. Move $c$ up a tiny step $\delta$: every value above gets $\delta$ closer, every value below gets $\delta$ further, so the total absolute error goes **down**. You stop improving only when as many values are above as below: at the median. With an even count, any point between the two middle values ties (the lesson shows this with the tips data: every guess from \$17.78 to \$17.81 is equally good).

### The mode and right-or-wrong scoring

If a guess scores 1 when exactly right and 0 otherwise (as when predicting a category), the best guess is the most common value: the mode. That's why the "majority class" is the baseline for every classifier.

In machine learning terms: a model trained with **mean squared error** (MSE) predicts a conditional *mean*, one trained with **mean absolute error** (MAE) predicts a conditional *median*, and a classifier that maximises accuracy predicts a conditional *mode*. See [M07-05 Regression metrics](../../../03-machine-learning/07-ml-foundations/05-regression-metrics/).

### Breakdown points

The **breakdown point** is the share of the data that can be replaced by arbitrarily bad values before a summary can be dragged arbitrarily far. With the 244 tips bills (exercise 4):

| Summary | Bad values needed to push it above \$100 | Breakdown point |
|---|---|---|
| mean | 1 | 0% (one value is enough) |
| 10% trimmed mean | 25 | 10% |
| median | 122 | 50%, the highest possible |

### The mean-median-mode rule can fail

"Mode < median < mean for a right-skewed distribution" is a rule of thumb. It's true for most everyday data, but it can fail, especially for discrete data or distributions with several peaks (von Hippel, 2005, below). Always look at the histogram too.

### Other means

- **Geometric mean**, $\sqrt[n]{x_1 x_2 \cdots x_n}$, for growth rates. An investment that gains 50% and then loses 50% ends at $1.5 \times 0.5 = 0.75$ of its start: the arithmetic mean of the returns (0%) says "no change", but the geometric mean of the growth factors, $\sqrt{0.75} \approx 0.866$, correctly says "−13.4% per year".
- **Harmonic mean**, $n / \sum (1/x_i)$, for rates over equal distances. Drive 60 km at 30 km/h and back at 90 km/h: the average speed is 45 km/h (harmonic), not 60 (arithmetic), because you spent longer at the slow speed. The **F1 score** in machine learning is the harmonic mean of precision and recall ([M07-06](../../../03-machine-learning/07-ml-foundations/06-classification-metrics/)).

</details>

## Summary

- **Mean** = total shared equally (the balance point); **median** = the middle value; **mode** = the most common value.
- **One outlier can drag the mean anywhere**; the median needs half the data to be bad. The median is **robust**.
- **The order tells the shape:** mode < median < mean for a long right tail, the reverse for a long left tail, all close when symmetric.
- **Choose by type, shape and question:** mode for labels, median for ordinal data and skewed numbers, mean for symmetric data and totals. Report both when they differ.
- **Weighted means** fix the average-of-averages trap.
- **ML link:** mean = best guess under squared error (MSE), median = under absolute error (MAE), mode = under right-or-wrong scoring. These are the baselines every model must beat.

## Further reading

- D. Diez, M. Çetinkaya-Rundel and C. Barr, [*OpenIntro Statistics*](https://www.openintro.org/book/os/) (free textbook), Section 2.1: "Examining numerical data".
- Darrell Huff (1954), *How to Lie with Statistics*, Chapter 2: "The Well-Chosen Average". A short, funny classic on misleading averages.
- P. T. von Hippel (2005), ["Mean, Median, and Skew: Correcting a Textbook Rule"](https://doi.org/10.1080/10691898.2005.11910556), *Journal of Statistics Education* 13(2). When the mean-median-mode order fails.
- pandas user guide: [Descriptive statistics](https://pandas.pydata.org/docs/user_guide/basics.html#descriptive-statistics)
- [Gapminder](https://www.gapminder.org/): the source of the world income and life expectancy data.

## Navigation

← Previous: [M01-01 Types of data](../01-types-of-data/) · Next: [M01-03 Range, variance, standard deviation, IQR](../03-spread-variance-std-iqr/) →
