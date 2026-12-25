# Kurtosis

*M01 Statistics & Probability · Part 1: Math · Lesson 5 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/05-kurtosis/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/05-kurtosis/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/05-kurtosis/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/05-kurtosis/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain what kurtosis measures: how **heavy the tails** are, that is, how prone the data is to extreme values<br>• bust the common myth that kurtosis measures "peakedness"<br>• tell kurtosis from **excess** kurtosis, and know which one your library reports<br>• calculate kurtosis from scratch and with SciPy and pandas<br>• recognise heavy tails in real data (stock market crashes) and explain why they matter for risk |
| **Before you start** | [M01-04 Skewness](../04-skewness/) (z-scores and moments), [M01-03 Spread](../03-spread-variance-std-iqr/). Python, NumPy, pandas and plotting from [Part 0](../../../00-foundations/00-python/) |
| **Time** | about 75–90 minutes (lesson 35, playground 25, exercises 30) |
| **Compute** | any laptop or free Google Colab, no GPU. The stock data downloads automatically, and there's an offline fallback |

## The picture

![Three curves with the same mean and spread, on a normal and on a logarithmic axis. They look alike on the first; on the second, the heavy-tailed curve lies far above the others at the edges.](images/tails-on-a-log-axis.png)

*Same centre, same spread. The difference is in how often extreme values turn up, and only the log axis shows it.*

## Why it matters

Between 1990 and 2025, the US stock market (the S&P 500 index) moved on average about 1.1% a day: its standard deviation. If daily moves followed a normal bell curve, a move of more than **4 standard deviations** should happen about **once every 60 years**.

It actually happened on **60 different days** in those 36 years. The worst, on 16 March 2020, was more than **10** standard deviations: an event a bell curve says should essentially never happen in the lifetime of the universe.

The bell curve got the *typical* day right, but the *extreme* days badly wrong. The extreme days are exactly the ones that ruin investors, overload hospitals, flood cities and crash servers. **Kurtosis** is the number that warns you about this: it measures how **heavy the tails** of a distribution are.

- **High kurtosis** means extreme values are much more common than a bell curve predicts. Plan for them.
- **Low kurtosis** means extremes are rarer than in a bell curve. The data is "boxed in".

## Intuition: it's about the tails

Imagine two datasets with the **same mean and the same standard deviation**. One is a normal bell curve. The other has most values packed closer to the middle, *plus* a few values very far out. To keep the same standard deviation, those far-out values are balanced by more values near the centre.

The second distribution has **heavier tails**, and therefore higher kurtosis. Its histogram also looks a bit pointier in the middle, which is why kurtosis was long described as "peakedness". **But the peak is a side effect. The tails are the cause.** You can build a distribution with a completely *flat* top and enormous kurtosis just by adding a few far-out values (the lesson does exactly this).

| Name | Excess kurtosis | Tails compared with a normal curve | Example |
|---|---|---|---|
| **Leptokurtic** ("slender") | **> 0** | heavier: more extreme values | daily stock returns, insurance claims, earthquake sizes |
| **Mesokurtic** ("middle") | **≈ 0** | the same | the normal distribution, measurement errors |
| **Platykurtic** ("flat") | **< 0** | lighter: values are "boxed in" | dice rolls, uniform random numbers, data with two humps |

## Definition and formula

Kurtosis is **the average of the z-scores raised to the fourth power**:

$$
\text{kurtosis} = \frac{1}{n}\sum_{i=1}^{n}\left(\frac{x_i - \bar{x}}{s}\right)^4
$$

It's the same recipe as skewness, but with a **4th power instead of a 3rd**:

| Symbol | Meaning |
|---|---|
| $x_i$ | one data value |
| $\bar{x}$ | the mean |
| $s$ | the standard deviation (dividing by $n$) |
| $\frac{x_i - \bar{x}}{s}$ | the z-score: how many SDs the value is from the mean |
| $(\dots)^4$ | raise it to the **fourth** power |
| $\frac{1}{n}\sum$ | take the average |

Why the fourth power?
1. **It's always positive.** Values on both sides count the same, so kurtosis says nothing about direction (that's skewness's job).
2. **It hugely exaggerates far-out values.** A value 1 SD away contributes $1^4 = 1$, but one 3 SDs away contributes $3^4 = 81$, and one 10 SDs away contributes **10,000**. Values within 1 SD of the mean contribute *less than 1* each. So the result is dominated by the **tails**. In the stock market data, the 20 most extreme days (0.2% of all days) produce over 60% of the total.

### Kurtosis vs excess kurtosis

For a **normal distribution, kurtosis = 3**. Because the normal curve is the natural comparison, people usually subtract 3:

$$
\text{excess kurtosis} = \text{kurtosis} - 3
$$

so the normal distribution scores **0**, heavy tails score **above 0**, and light tails **below 0**.

| Tool | Reports |
|---|---|
| `scipy.stats.kurtosis(x)` | **excess** kurtosis (the default is `fisher=True`) |
| `scipy.stats.kurtosis(x, fisher=False)` | plain kurtosis (normal = 3) |
| `pandas.Series.kurt()` | **excess** kurtosis, with a small-sample correction |

**Always check which one a number is.** "Kurtosis = 3" might mean "perfectly normal" or "quite heavy-tailed", depending on the tool.

### How big is big?

There's no universal scale, but as a rough guide for excess kurtosis:

| Excess kurtosis | Description |
|---|---|
| below −1 | very light tails (often a flat or two-humped shape) |
| −1 to +1 | close to normal tails |
| +1 to +3 | noticeably heavy tails |
| above +3 | very heavy tails: expect extreme values |

Kurtosis estimates are **even noisier than skewness**: one extreme value can change them dramatically, and small samples are unreliable. For some heavy-tailed distributions, the true kurtosis is **infinite**, so the sample value never settles down no matter how much data you collect.

## Kurtosis in practice

- **Finance and risk:** heavy tails mean crashes and booms are far more likely than a normal model says. Risk models that assume normality underestimate danger.
- **Outlier detection:** a large kurtosis is a red flag that a few extreme values are present. Find out whether they are real or errors ([M04-05](../../../02-data-science/04-data-wrangling/05-detecting-handling-outliers/)).
- **Statistics and machine learning:** many methods assume roughly normal tails. Heavy tails make averages unstable and can dominate squared-error losses (more in [M07](../../../03-machine-learning/07-ml-foundations/)).
- **Aggregating helps:** adding up many independent-ish values brings the tails back toward normal. Daily stock returns have excess kurtosis of about 11, weekly about 6, monthly about 1. This is the [Central Limit Theorem](../16-lln-and-clt/) at work.

<details>
<summary><strong>Optional deep dive: the fourth moment, the small-sample correction, and why "peakedness" is wrong</strong></summary>

### The fourth standardized moment

With the central moments $m_k = \frac{1}{n}\sum (x_i - \bar{x})^k$ from the skewness lesson, kurtosis is the **fourth standardized moment**:

$$
\text{kurtosis} = \frac{m_4}{m_2^2}, \qquad g_2 = \frac{m_4}{m_2^2} - 3 \;\; (\text{excess})
$$

For a normal distribution $m_4 = 3\sigma^4$, which is where the famous 3 comes from.

### The small-sample correction

`pandas` (and `scipy.stats.kurtosis(..., bias=False)`) report a corrected excess kurtosis:

$$
G_2 = \frac{(n-1)}{(n-2)(n-3)}\Big[(n+1)\,g_2 + 6\Big]
$$

For large $n$ it's almost identical to $g_2$. For small $n$ it can differ a lot.

### How noisy is it?

For normal data, the standard error of the sample excess kurtosis is roughly $\sqrt{24/n}$: about 1.1 for $n = 20$, and 0.15 for $n = 1000$. That's twice the noise of skewness ($\sqrt{6/n}$). For heavy-tailed data the noise is much worse.

### When kurtosis is infinite

A Student-t distribution with $\nu$ degrees of freedom has excess kurtosis $6/(\nu - 4)$ for $\nu > 4$, and **infinite** kurtosis for $\nu \le 4$. Sample kurtosis from such data keeps jumping up every time a new extreme value arrives. The interactive notebook lets you watch this happen.

### Why kurtosis is not "peakedness"

Write each z-score's contribution as $z^4$. Every value inside $|z| < 1$ contributes less than 1, so the whole centre of the distribution can add at most 1 to the kurtosis. Everything above that comes from the tails. P. H. Westfall (2014) showed formally that kurtosis is determined almost entirely by the tails and tells you essentially nothing about the shape of the peak. Distributions with flat tops can have huge kurtosis, and pointy ones can have low kurtosis.

### Bimodal data is platykurtic

Data with two separated humps (like iris petal lengths: one small species and two large ones) has many values far from the mean in *both* directions, but **no long tails**. The SD becomes large, so few values are far out *in SD units*, and kurtosis drops below 3. The minimum possible kurtosis, 1 (excess −2), occurs for a 50/50 split between two values.

</details>

## Summary

- **Kurtosis measures tail heaviness:** how prone the data is to extreme values, compared with a normal curve.
- **It is the average of z-scores to the 4th power.** The 4th power makes the tails dominate completely.
- **Normal = 3, so excess kurtosis = kurtosis − 3**: normal 0, heavy tails above 0, light tails below 0. Check which one your tool reports (SciPy and pandas report excess by default).
- **It is not "peakedness".** The peak is a side effect; the tails drive the number.
- **Kurtosis is fragile:** one extreme value can change it a lot, small samples are unreliable, and for some distributions it is infinite.
- **Heavy tails matter most where extremes matter most:** finance, risk, insurance and outlier detection.

## Further reading

- P. H. Westfall (2014), "Kurtosis as Peakedness, 1905–2014. R.I.P.", *The American Statistician* 68(3)
- NIST/SEMATECH e-Handbook of Statistical Methods: [Measures of Skewness and Kurtosis](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35b.htm)
- SciPy documentation: [`scipy.stats.kurtosis`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kurtosis.html)
- N. N. Taleb, *The Black Swan* (2007): a non-technical book about rare, extreme events and why we underestimate them
- Data: S&P 500 index prices from [Yahoo Finance](https://finance.yahoo.com/quote/%5EGSPC/) (via the `yfinance` package) or [FRED](https://fred.stlouisfed.org/series/SP500)

## Navigation

← Previous: [M01-04 Skewness](../04-skewness/) · Next: [M01-06 Percentiles, quantiles, box plots, z-scores](../06-percentiles-box-plots-z-scores/) →
