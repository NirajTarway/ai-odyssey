# Range, variance, standard deviation, IQR

*M01 Statistics & Probability · Part 1: Math · Lesson 3 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/03-spread-variance-std-iqr/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/03-spread-variance-std-iqr/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/03-spread-variance-std-iqr/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/03-spread-variance-std-iqr/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • calculate the range, variance, standard deviation and IQR from scratch and with pandas<br>• explain, with a simulation, why the sample variance divides by n − 1<br>• tell robust measures (IQR, MAD) from fragile ones (range, SD) and choose between them<br>• read what one standard deviation means (the 68-95 rule) and when that rule fails<br>• compare spreads across different units with the coefficient of variation |
| **Before you start** | [Lesson 2: Mean, median, mode](../02-mean-median-mode/), plus Python basics and [pandas](../../../00-foundations/00-python/05-pandas-essentials/) from Part 0 |
| **Time** | about 90 minutes (lesson 40, playground 20, exercises 30) |
| **Compute** | any laptop or free Google Colab, no GPU. The penguins data downloads in a second; the notebooks fall back to a simulated copy if you're offline |

## The picture

![Dot plot of waiting times on two bus routes. Both average 10 minutes, but route A stays between 8 and 12 minutes while route B ranges from 1 to 19.](images/same-average-different-spread.png)

*Both routes make you wait 10 minutes on average. Which one would you take to a job interview?*

## Why it matters

Two bus routes both have an average wait of 10 minutes. On Route A you always wait 8 to 12 minutes; on Route B anywhere from 1 to 19. For a job interview you'd take Route A every time, yet the averages can't tell them apart.

A centre (mean or median) says where the data sits; a **measure of spread** says how far the values stray from it. You need both, always. Spread also runs through the rest of the course:
- **Feature scaling** divides each column by its SD (or IQR) so that no column dominates a model just because of its units.
- **Variance is information:** a column that never varies can't predict anything, and PCA keeps the directions with the most variance.
- **The baseline error** of always predicting the mean is exactly the variance, and the regression score R² compares a model's error with it.
- **Hypothesis tests** ask whether a difference between groups is large *compared with the spread* inside them.

## Intuition

Start from each value's **deviation** from the mean. The deviations always add up to zero (that's what makes the mean the balance point), so you can't simply average them. Remove the signs first:

| Measure | Recipe | Units | Robust to outliers? |
|---|---|---|---|
| **Range** | max − min | data units | no: decided by the two most extreme values |
| **Variance** | average **squared** deviation from the mean | data units **squared** | no: squares give far values a huge weight |
| **Standard deviation (SD)** | √variance: a "typical distance from the mean" | data units | no |
| **IQR** | Q3 − Q1: the width of the middle half | data units | **yes** |
| **MAD** | median of the distances from the median | data units | **yes** |

```
  fragile, uses every value's size        robust, uses positions in the sorted data

  centre:  mean                           centre:  median
  spread:  standard deviation, range      spread:  IQR, MAD

  report:  mean ± SD                      report:  median and IQR
  when:    roughly symmetric, no outliers when:    skewed, or outliers possible
```

With the penguins: one typing mistake (3,750 g entered as 37,500 g) made the Adelie SD **6 times** bigger (459 g → 2,789 g) and the range 18 times bigger, while the IQR (650 g) and the MAD (300 g) didn't change at all.

## Definitions

For a sample $x_1, \dots, x_n$ with mean $\bar{x}$:

| | Formula |
|---|---|
| **Range** | $x_{\max} - x_{\min}$ |
| **Sample variance** | $s^2 = \dfrac{\sum_{i=1}^{n} (x_i - \bar{x})^2}{n - 1}$ |
| **Population variance** (every member measured) | $\sigma^2 = \dfrac{\sum_{i=1}^{N} (x_i - \mu)^2}{N}$ |
| **Standard deviation** | $s = \sqrt{s^2}$ |
| **Quartiles** | Q1, Q2 (median), Q3: the values with 25%, 50%, 75% of the data below them |
| **Interquartile range** | $\text{IQR} = Q_3 - Q_1$ |
| **Median absolute deviation** | $\text{MAD} = \text{median}(\lvert x_i - \text{median}(x) \rvert)$ |
| **Coefficient of variation** | $\text{CV} = s / \bar{x}$ (ratio-scale data only) |

### Reading an SD: the 68-95 rule

For roughly **bell-shaped** data, about **68%** of values lie within 1 SD of the mean and about **95%** within 2 SDs. Penguin body mass follows it closely (68% and 97%). Restaurant bills, which have a long right tail, don't: 72% are within 1 SD, and "mean − 2 SD" is \$1.98, a lower limit that means nothing.

### In NumPy and pandas

| Task | Code |
|---|---|
| SD, variance | `s.std()`, `s.var()` (pandas: **n − 1** by default) |
| the same in NumPy | `np.std(x, ddof=1)`, `np.var(x, ddof=1)` (NumPy's default is **n**!) |
| range | `np.ptp(x)` or `s.max() - s.min()` |
| quartiles, IQR | `s.quantile([0.25, 0.5, 0.75])`, `scipy.stats.iqr(x)` |
| MAD | `scipy.stats.median_abs_deviation(x)` |
| per group | `df.groupby("species")["body_mass_g"].agg(["std", "var"])` |

`ddof` means "delta degrees of freedom": the number subtracted from n. Set it explicitly whenever results must match.

<details>
<summary><strong>Optional deep dive: why n − 1, a rule for any shape, and robust SDs</strong></summary>

### Why n − 1 (Bessel's correction)

Let the population have mean $\mu$ and variance $\sigma^2$. The same identity as in Lesson 2's deep dive splits each squared distance from $\mu$:

$$\sum (x_i - \mu)^2 = \sum (x_i - \bar{x})^2 + n(\bar{x} - \mu)^2$$

Take the average over all possible samples. On the left, each term averages $\sigma^2$, so the total is $n\sigma^2$. The sample mean wobbles around $\mu$ with variance $\sigma^2 / n$ (you'll meet this in the lesson on the central limit theorem), so the last term averages $n \cdot \sigma^2/n = \sigma^2$. Therefore

$$\text{average of } \sum (x_i - \bar{x})^2 = n\sigma^2 - \sigma^2 = (n - 1)\,\sigma^2$$

and dividing by $n - 1$ gives exactly $\sigma^2$ on average. Dividing by $n$ gives $\frac{n-1}{n}\sigma^2$: the underestimate seen in the lesson's simulation (50% with 2 values, 80% with 5).

**Degrees of freedom, intuitively:** the n deviations from $\bar{x}$ must add up to zero, so once you know n − 1 of them, the last one is fixed. Only n − 1 pieces of information about the spread are free.

**The SD is still slightly biased.** n − 1 makes the *variance* right on average, but the square root bends, so the average sample SD is a little too small (about 80% of the truth with n = 2, 95% with n = 5). Exercise 4 shows it by simulation. In practice everyone uses the n − 1 SD anyway.

### Chebyshev's rule: works for any shape

The 68-95 rule needs a bell shape. **Chebyshev's inequality** needs nothing: for *any* data, at least $1 - 1/k^2$ of the values lie within $k$ SDs of the mean. So at least **75%** within 2 SDs and at least **89%** within 3 SDs, whatever the shape. It's a guaranteed minimum, usually far below the real share.

### Robust stand-ins for the SD

For bell-shaped data, the IQR is about 1.35 SDs and the MAD about 0.67 SDs. So these robust versions estimate the SD while ignoring outliers:

- $\text{SD} \approx \text{IQR} / 1.349$
- $\text{SD} \approx 1.4826 \times \text{MAD}$ (`median_abs_deviation(x, scale="normal")` does this for you)

For the Adelies: 650 / 1.349 ≈ 482 g and 1.4826 × 300 ≈ 445 g, both close to the actual SD (459 g). With the typo, the SD jumped to 2,789 g, while these two estimates stayed where they were. Robust scaling in machine learning (scikit-learn's `RobustScaler`) uses the median and IQR for exactly this reason.

### Why squares and not absolute values?

The mean absolute deviation (average |deviation|) is a perfectly good measure and easier to explain. Squares won historically because they make the algebra easy: the variance of a sum of independent quantities is the sum of their variances, the identity above works, and squared error leads straight to the mean (Lesson 2) and to least-squares regression. The price is sensitivity to outliers.

</details>

## Summary

- **A centre is never enough**: always report a spread too.
- **Range** = max − min: simple, but set by the two most extreme values.
- **Variance** = average squared deviation (squared units); **SD** = its square root, a typical distance from the mean.
- **Divide by n − 1 for a sample** (pandas' default; NumPy needs `ddof=1`): dividing by n underestimates the variance by the factor (n − 1) / n.
- **IQR** (middle half) and **MAD** are robust; **range** and **SD** are fragile. Report mean ± SD for symmetric data, median and IQR for skewed data or data with outliers.
- **68-95 rule** for bell-shaped data; **CV** = SD / mean to compare spreads in different units.

## Further reading

- D. Diez, M. Çetinkaya-Rundel and C. Barr, [*OpenIntro Statistics*](https://www.openintro.org/book/os/) (free textbook), Section 2.1: variance, standard deviation, box plots and robust statistics.
- [Seeing Theory: Basic Probability](https://seeing-theory.brown.edu/basic-probability/) (Brown University): interactive visuals of expectation and variance.
- P. J. Rousseeuw and C. Croux (1993), "Alternatives to the Median Absolute Deviation", *Journal of the American Statistical Association* 88(424): 1273–1283. On robust measures of spread.
- pandas user guide: [Descriptive statistics](https://pandas.pydata.org/docs/user_guide/basics.html#descriptive-statistics)
- [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/): the source of the penguins dataset (Gorman, Williams and Fraser, 2014)

## Navigation

← Previous: [M01-02 Mean, median, mode](../02-mean-median-mode/) · Next: [M01-04 Skewness](../04-skewness/) →
