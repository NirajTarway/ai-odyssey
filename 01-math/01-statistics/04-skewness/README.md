# Skewness

*M01 Statistics & Probability · Part 1: Math · Lesson 4 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/04-skewness/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/04-skewness/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/04-skewness/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/04-skewness/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain what skewness measures and tell left (negative) from right (positive) skew<br>• predict how skew pulls the mean away from the median<br>• calculate skewness from scratch and with SciPy and pandas<br>• judge whether a skewness value is small, moderate or large<br>• reduce skew with log, square-root, Box-Cox and Yeo-Johnson transforms |
| **Before you start** | [M01-02 Mean, median, mode](../02-mean-median-mode/) and [M01-03 Spread: variance and standard deviation](../03-spread-variance-std-iqr/). Python basics, NumPy, pandas and plotting from [Part 0](../../../00-foundations/00-python/) |
| **Time** | about 60–75 minutes (lesson 30, playground 15, exercises 30) |
| **Compute** | any laptop or free Google Colab, no GPU, no downloads needed for the lesson |

## The picture

![Three histograms. Left-skewed: the mean lies left of the median. Symmetric: both agree. Right-skewed: the mean lies right of the median.](images/three-shapes.png)

*Look at the tail, not the peak: the long tail names the skew, and pulls the mean towards it.*

## Why it matters

In 2007, the **average** income per person across 142 countries was about **\$11,700** a year. Does that describe a typical country? No: the **median** country had about **\$6,100**, roughly half the average.

The reason is a handful of very rich countries. They stretch the data out to the right, and they drag the mean along with them. That lopsidedness is called **skewness**, and it shows up everywhere: incomes, house prices, city sizes, website visits, insurance claims, the time it takes to fix a bug.

If you don't notice it, you will:
- describe "typical" values wrongly (as above)
- pick the wrong summary (mean instead of median)
- feed lopsided data into methods that work best with balanced data, which includes many statistical tests and machine learning models you'll meet later

## Intuition: the tail tells the tale

Picture a histogram. Most of the data piles up in one place, the **peak**. If the data trails off further on one side than the other, that long thin side is the **tail**.

**A distribution is skewed in the direction of its long tail.**

| Shape | Tail points | Skewness | Mean vs median (usually) | Real example |
|---|---|---|---|---|
| Right-skewed (positive) | to the right, toward big values | **> 0** | mean **>** median | incomes, house prices, population |
| Symmetric | both sides alike | **≈ 0** | mean **≈** median | adult heights, measurement errors |
| Left-skewed (negative) | to the left, toward small values | **< 0** | mean **<** median | life expectancy today, easy exam scores |

Why does the mean move? The mean uses every value, so a few extreme values in the tail pull it toward the tail. The median only cares about the middle position, so it barely moves. In a right-skewed distribution the order is usually **mode < median < mean**. In a left-skewed one it's reversed.

> A common trap: people often name the skew after the side where the *peak* is. It's the other way round. Right skew has its peak on the **left** and its long tail on the **right**.

## Definition and formula

Skewness is **the average of the cubed z-scores**:

$$
\text{skewness} = \frac{1}{n}\sum_{i=1}^{n}\left(\frac{x_i - \bar{x}}{s}\right)^3
$$

In words, piece by piece:

| Symbol | Meaning |
|---|---|
| $x_i$ | one data value |
| $\bar{x}$ | the mean of all values |
| $s$ | the standard deviation (here calculated by dividing by $n$) |
| $\frac{x_i - \bar{x}}{s}$ | the **z-score**: how many standard deviations the value is from the mean |
| $(\dots)^3$ | **cube** it |
| $\frac{1}{n}\sum$ | take the average |

Why cube the z-scores?
1. **Cubing keeps the sign.** Values above the mean give positive contributions, values below give negative ones, so the two sides compete. Squaring would make everything positive and lose the direction.
2. **Cubing exaggerates big distances.** A value 3 SDs away contributes $3^3 = 27$, while one 1 SD away contributes just 1. So the result is decided by the **tail**, which is exactly what we want to measure.
3. **Dividing by $s$ removes units.** Skewness has no units, so you can compare the skew of incomes in dollars with that of heights in centimetres.

If the tails balance out, the positive and negative cubes cancel and skewness is near 0. If one tail is longer, its big cubes win.

### How big is big?

A common **rule of thumb**, not a law:

| \|skewness\| | Description |
|---|---|
| below 0.5 | roughly symmetric |
| 0.5 to 1 | moderately skewed |
| above 1 | highly skewed |

With small samples (say, under 50 values), skewness estimates jump around a lot. Don't trust a single number from a small sample. The lesson notebook shows this with a simulation.

### Library differences

You'll see slightly different numbers from different tools:
- `scipy.stats.skew(x)` uses the formula above (the "population" version, $g_1$).
- `pandas.Series.skew()` and `scipy.stats.skew(x, bias=False)` use a small-sample correction ($G_1$), which makes the value slightly larger in size.

For large datasets the difference is tiny. For small ones it matters, and the deep dive below explains it.

## Fixing skew: transformations

Sometimes you want to make skewed data more symmetric, for example before a method that assumes balanced data. You apply a function to every value:

| Transform | Use for | Needs | Strength |
|---|---|---|---|
| Square root $\sqrt{x}$ | mild right skew, counts | $x \ge 0$ | gentle |
| Log $\log(x)$ | strong right skew (incomes, prices) | $x > 0$ (use $\log(1+x)$ if there are zeros) | strong |
| Box-Cox | right skew; finds the best power automatically | $x > 0$ | adaptive |
| Yeo-Johnson | any skew, any sign of data | nothing | adaptive |
| Reflect, then log: $\log(\max + 1 - x)$ | left skew | nothing | strong, but flips the order |

**After transforming, results are in new units.** "Log-dollars" are hard to explain to people, so always translate the results back (for example, back-transforming the mean of logs gives the *geometric mean*, which sits close to the median).

<details>
<summary><strong>Optional deep dive: moments, the small-sample correction, and when the mean-median rule fails</strong></summary>

### Moments

The **k-th central moment** of data is the average of $(x_i - \bar{x})^k$:
- the 1st central moment is always 0
- the 2nd is the variance, $m_2$
- the 3rd, $m_3 = \frac{1}{n}\sum (x_i - \bar{x})^3$, carries the skew information

To make it unit-free, divide by the standard deviation cubed. This gives the **third standardized moment**:

$$
g_1 = \frac{m_3}{m_2^{3/2}}
$$

This is exactly "the average of the cubed z-scores" when the z-scores use the SD that divides by $n$. The next lesson, kurtosis, is the **fourth** standardized moment.

### The small-sample correction

$g_1$ is biased in small samples: on average it underestimates the true skewness. The adjusted Fisher-Pearson coefficient corrects this:

$$
G_1 = g_1 \cdot \frac{\sqrt{n(n-1)}}{n-2}
$$

`pandas` and `scipy.stats.skew(..., bias=False)` report $G_1$. For $n = 142$ countries the factor is about 1.011. For $n = 10$ it's about 1.19.

### How uncertain is a skewness estimate?

For data that really comes from a normal distribution, the standard error of the sample skewness is approximately

$$
SE \approx \sqrt{6/n}
$$

So with $n = 20$, $SE \approx 0.55$: a perfectly symmetric population will often show a sample skewness beyond ±0.5. With $n = 1000$, $SE \approx 0.08$. This is why the rule-of-thumb table needs a decent sample size.

### The mean-median rule isn't guaranteed

"Right skew ⇒ mean > median" is true for most textbook distributions, but it's **not a theorem**. Distributions with several peaks, or discrete data, can break it (see von Hippel, 2005, below). Treat it as a strong hint, not a proof.

An older alternative measure built on the idea is **Pearson's second skewness coefficient**: $3(\bar{x} - \text{median})/s$.

### Why Box-Cox works

Box-Cox applies $\frac{x^\lambda - 1}{\lambda}$ (or $\log x$ when $\lambda = 0$) and picks the $\lambda$ that makes the result look most like a normal distribution. A $\lambda$ near 0 means "log was about right". A $\lambda$ of 0.5 is close to a square root, and 1 means "leave it alone". Yeo-Johnson extends the same idea to zero and negative values.

</details>

## Summary

- **Skewness measures lopsidedness**, in the direction of the long tail: positive means a right tail, negative means a left tail, and about 0 means balanced.
- **It is the average cubed z-score.** Cubing keeps the direction and lets the tail dominate.
- **Skew drags the mean toward the tail.** In skewed data the median is usually the better "typical" value.
- **Rule of thumb:** |skew| < 0.5 is roughly symmetric, 0.5–1 moderate, > 1 high. Don't trust it on small samples.
- **Log, square root, Box-Cox and Yeo-Johnson** reduce right skew. Reflect first, or use Yeo-Johnson, for left skew. Remember results are then in transformed units.

## Further reading

- NIST/SEMATECH e-Handbook of Statistical Methods: [Measures of Skewness and Kurtosis](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35b.htm)
- SciPy documentation: [`scipy.stats.skew`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.skew.html)
- scikit-learn documentation: [`PowerTransformer`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PowerTransformer.html) (Box-Cox and Yeo-Johnson for machine learning pipelines, used later in M04)
- P. T. von Hippel (2005), "Mean, Median, and Skew: Correcting a Textbook Rule", *Journal of Statistics Education* 13(2)
- [Gapminder](https://www.gapminder.org/): the source of the country data used in this lesson

## Navigation

← Previous: [M01-03 Spread: variance, standard deviation, IQR](../03-spread-variance-std-iqr/) · Next: [M01-05 Kurtosis](../05-kurtosis/) →
