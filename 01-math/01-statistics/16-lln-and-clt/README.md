# The law of large numbers and the central limit theorem

*M01 Statistics & Probability · Part 1: Math · Lesson 16 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/16-lln-and-clt/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/16-lln-and-clt/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/16-lln-and-clt/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/16-lln-and-clt/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain the **law of large numbers**: why averages of random draws settle on the true mean<br>• compute the **standard error** σ/√n, and see why precision grows only with the square root of the sample size<br>• use the **central limit theorem** to treat averages (and sums, proportions, medians) as normal<br>• judge **how large "large" is** from the data's skewness, instead of trusting "n = 30"<br>• build an interval **average ± 1.96 s/√n** and check how often it really covers the mean<br>• recognise **when both theorems fail**: infinite variance and dependent data |
| **Before you start** | [Lesson 11: Random variables](../11-random-variables-expectation-variance/) (variance of sums), [Lesson 14: Continuous distributions](../14-continuous-distributions/) (the normal, Q-Q plots) and [Lesson 15: More distributions](../15-more-distributions/) (power laws) |
| **Time** | about 135 minutes (lesson 55, playground 35, exercises 45) |
| **Compute** | any laptop or free Google Colab, no GPU. The Ames house sales (about 1 MB) download through scikit-learn in seconds, with an offline fallback |

## The picture

![Four histograms of average house prices, for samples of 1, 5, 30 and 100 houses. The first is skewed; the last fits a narrow bell curve.](images/averages-become-normal.png)

*House prices are skewed, but averages of house prices aren't: average enough of anything (with a finite variance) and a bell curve appears.*

## Why it matters

Almost every number in data science is an **average**: a test-set accuracy, a click rate, a mean error, a mini-batch gradient. These two theorems say how far such an average can be trusted:

- **The law of large numbers** says that the average converges on the truth as you collect more data.
- **The central limit theorem** says how far off it is likely to be, and that the error is approximately normal, **whatever the shape of the data**. That is what makes confidence intervals, A/B tests and error bars on model accuracy possible.
- **The square root** is the price of precision: to halve an error you need 4 times the data.
- Knowing **when they fail** (heavy tails, dependent data) keeps you from trusting intervals that are wrong.

## Intuition

```
  one house price      anywhere from 13,000 to 755,000 dollars   (skewed, SD 79,873)
  average of 4         SD 39,937                                  (half the spread)
  average of 100       SD 7,987, nearly normal                    (a tenth of the spread)
  average of 10,000    SD 799                                     (a hundredth)
```

**Averaging cancels errors**: a few expensive houses are balanced by many cheap ones. The more values you average, the less any one of them matters, and the closer the average's distribution gets to a narrow bell curve.

## Definitions

| Term | Definition |
|---|---|
| **law of large numbers (LLN)** | the average X̄ₙ of n independent draws converges to the population mean μ as n grows |
| **standard error (SE)** | the SD of an estimate across samples; for an average, σ/√n (estimated by s/√n) |
| **sampling distribution** | the distribution of a statistic (an average, a median...) over all the samples you could have drawn |
| **central limit theorem (CLT)** | if σ is finite, X̄ₙ is approximately Normal(μ, σ/√n) for large n, whatever the population's shape |
| **skewness of an average** | about γ/√n for a population with skewness γ; below 0.5 needs n ≥ 4γ² |
| **coverage** | the share of samples whose interval contains the true value; a 95% interval should cover 95% |
| **finite-population correction** | sampling b of N without replacement multiplies the SE by √((N − b)/(N − 1)) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| the Ames house prices (the population) | 2,930 sales: mean 180,796, median 160,000, SD 79,873, skewness 1.74 |
| SD of averages of n = 1, 5, 30, 100 prices | matches σ/√n; skewness 1.63, 0.77, 0.35, 0.20 |
| lot areas (skewness 12.8): skewness of averages of 30, 100, 500 | 2.33, 1.21, 0.57: "n = 30" is far from enough |
| coverage of average ± 1.96 s/√n for prices, n = 10 / 30 / 100 / 500 | 0.886 / 0.920 / 0.937 / 0.948 |
| the same for lot areas | 0.867 / 0.880 / 0.879 / 0.897 |
| averages of 100 Pareto values, a = 3 vs a = 1.5 (infinite variance) | skewness 1.1 vs 23.6; the CLT fails for the second |

<details>
<summary><strong>Optional deep dive: why σ/√n, and why normal?</strong></summary>

### The standard error

For independent X₁, ..., Xₙ with variance σ², Var(X₁ + ⋯ + Xₙ) = nσ² (Lesson 11), so Var(X̄ₙ) = nσ²/n² = σ²/n and SD(X̄ₙ) = σ/√n. The weak law of large numbers follows from Chebyshev's inequality: P(|X̄ₙ − μ| > ε) ≤ σ²/(nε²) → 0.

### Why the limit is normal

Standardise each value, Zᵢ = (Xᵢ − μ)/σ. The characteristic function of the standardised sum (Z₁ + ⋯ + Zₙ)/√n is φ(t/√n)ⁿ = (1 − t²/(2n) + o(1/n))ⁿ → e^(−t²/2), the characteristic function of the standard normal. Only the mean and the variance survive the limit: every other feature of the population's shape washes out.

### How fast

The skewness of a sum of n independent copies is γ/√n and its excess kurtosis κ/n. The **Berry-Esseen theorem** bounds the error of the normal approximation by C · E|X − μ|³/(σ³√n): heavy right tails (a large third moment) mean slow convergence.

### When it fails

With infinite variance (Pareto with a ≤ 2), sums of n values grow like n^(1/a) and converge, after rescaling, to a **stable** distribution, not a normal one. The Cauchy distribution has no mean at all: the average of n Cauchy values is again Cauchy, with the same spread.

</details>

## Summary

- **Law of large numbers:** the average of n independent draws converges to the population mean.
- **Standard error:** σ/√n. Ten times more data gives about 3 times more precision.
- **Central limit theorem:** averages, sums and proportions (and medians and trimmed means) are approximately normal for large n, whatever the data's shape, if σ is finite.
- **How large is large:** the skewness of an average is about γ/√n. Mildly skewed data is fine at n = 30, very skewed data needs hundreds or thousands; a log transform can help.
- **Inference:** average ± 1.96 s/√n covers the mean about 95% of the time, once the CLT has kicked in.
- **Limits:** infinite variance and dependence break the usual results. The LLN doesn't "balance" past outcomes: it dilutes them.

## Further reading

- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press, chapter 10 (inequalities and limit theorems). Free online at [stat110.net](https://stat110.net).
- D. De Cock (2011), "Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project", *Journal of Statistics Education* 19(3). The house sales used throughout.
- T. Hesterberg (2015), "What Teachers Should Know About the Bootstrap", *The American Statistician* 69(4): 371–386. Shows, by simulation, how slowly the CLT can work for skewed data.
- S. McCandlish, J. Kaplan, D. Amodei and the OpenAI Dota team (2018), "An Empirical Model of Large-Batch Training", arXiv:1812.06162. Gradient noise and the choice of batch size, the topic of the challenge.
- Data: the [Ames Housing dataset](https://www.openml.org/d/43926) on OpenML (via `sklearn.datasets.fetch_openml`).

## Navigation

← Previous: [M01-15 More distributions](../15-more-distributions/) · Next: [M01-17 Monte Carlo simulation](../17-monte-carlo-simulation/) →
