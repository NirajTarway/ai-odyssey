# Continuous distributions: uniform, normal, exponential and the multivariate normal

*M01 Statistics & Probability · Part 1: Math · Lesson 14 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/14-continuous-distributions/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/14-continuous-distributions/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/14-continuous-distributions/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/14-continuous-distributions/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read a **probability density function** (PDF) and a **cumulative distribution function** (CDF), and explain why P(X = x) = 0 for a continuous variable<br>• use the **uniform**, **normal** and **exponential** distributions, and say when each fits<br>• check a model with the **68-95-99.7 rule** and a **Q-Q plot**<br>• explain the exponential's **memorylessness**, and test it on real waiting times<br>• fit a **multivariate normal**, and find unusual points with the **Mahalanobis distance** |
| **Before you start** | [Lesson 11: Random variables](../11-random-variables-expectation-variance/) (CDF, expected value, variance), [Lesson 13: Discrete distributions](../13-discrete-distributions/) (the Poisson and the geometric) and [Lesson 6](../06-percentiles-box-plots-z-scores/) (z-scores) |
| **Time** | about 135 minutes (lesson 55, playground 35, exercises 45) |
| **Compute** | any laptop or free Google Colab, no GPU. The penguin data (15 KB) and the earthquake catalogue (0.6 MB) download in seconds, each with an offline fallback |

## The picture

![Bell curve with shaded bands: 68.3% of values within 1 standard deviation, 95.4% within 2 and 99.7% within 3.](images/68-95-997.png)

*The rule worth remembering for any normal distribution: 68%, 95%, 99.7%.*

## Why it matters

Heights, weights, times, prices and sensor readings are **measurements**, not counts: they can take any value in a range. Their distributions are described by a **density**, and three of them cover a large share of practical work.

- **The normal** is the default model for measurement error and for averages (the reason is the central limit theorem, Lesson 16). Z-scores, confidence intervals and linear regression all rest on it.
- **The exponential** describes waiting times between random events: time to the next customer, the next failure, the next big earthquake.
- **The multivariate normal** models several measurements at once, with their correlations. It underlies anomaly detection, Gaussian classifiers, Gaussian mixture models and the latent space of variational autoencoders.

## Intuition

**A density is not a probability; an area is.** For a continuous variable, the chance of any single exact value is 0. Probabilities come from areas under the PDF: P(a < X < b) is the area between a and b. That's why a density can be bigger than 1 (a narrow normal peaks at 3.99).

```
  uniform(a, b)        flat: every value in [a, b] equally likely      seconds past the minute of an earthquake
  normal(μ, σ)         bell: symmetric, thin tails                     one species' flipper lengths
  exponential(λ)       highest at 0, long right tail, no memory        days between big earthquakes
  multivariate normal  a tilted elliptical "hill" in 2-D (or more)     bill length and depth together
```

**Check the fit before trusting the tails.** A Q-Q plot puts the data's quantiles against the model's: a straight line means a good fit, curves show skewness or heavy tails. Questions about rare events ("how many penguins above 200 mm?") are exactly where a wrong model misleads most.

## Definitions

| Distribution | PDF | Mean | Variance | `scipy.stats` |
|---|---|---|---|---|
| **Uniform(a, b)** | 1/(b − a) on [a, b] | (a + b)/2 | (b − a)²/12 | `uniform(loc=a, scale=b-a)` |
| **Normal(μ, σ)** | e^(−(x − μ)²/(2σ²)) / (σ√(2π)) | μ | σ² | `norm(loc=μ, scale=σ)` |
| **Exponential(λ)** | λ e^(−λx) for x ≥ 0 | 1/λ | 1/λ² | `expon(scale=1/λ)` |
| **Multivariate normal(μ, Σ)** | a bell in d dimensions, set by the mean vector μ and the covariance matrix Σ | μ | Σ | `multivariate_normal(mean, cov)` |

| Term | Definition |
|---|---|
| **PDF** | f(x): the height of the density curve; probabilities are areas under it |
| **CDF** | F(x) = P(X ≤ x), the area to the left of x; `cdf`, and `sf` = 1 − F for the right tail |
| **68-95-99.7 rule** | for a normal, the shares within 1, 2 and 3 SDs of the mean |
| **Q-Q plot** | sorted data against the model's quantiles: a straight line means a good fit |
| **memoryless** | P(T > s + t given T > s) = P(T > t): having waited doesn't change the remaining wait |
| **Mahalanobis distance** | the distance from the mean in "SDs", taking correlations into account; its square follows a chi-squared distribution with d degrees of freedom for a d-dimensional normal |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| seconds past the minute of 3,729 M6+ earthquakes | mean 29.67, SD 17.28: Uniform(0, 60) predicts 30 and 17.32 |
| Adelie flipper length (151 penguins) | mean 190.0 mm, SD 6.52 mm; within 1/2/3 SD: 70.9%, 95.4%, 99.3% |
| P(Adelie flipper > 200 mm) | normal 0.062, data 0.046 |
| days between M7+ earthquakes (370 waits) | mean 24.6, SD 27.8: close, as the exponential requires; P(> 60 days) 0.100 vs 0.087 |
| ...but within a day | 9.7% of waits, against 4% for an exponential: big earthquakes trigger others |
| Gentoo bill length and depth | correlation 0.643; shares inside Mahalanobis distance 1/2/3: 39.0%, 88.6%, 98.4% (normal: 39.3%, 86.5%, 98.9%) |
| the most unusual Gentoo | bill 44.4 mm long (z −1.0), 17.3 mm deep (z +2.4): unusual only in combination, d = 4.08 |

<details>
<summary><strong>Optional deep dive: where the formulas come from</strong></summary>

### Why the uniform's SD is (b − a)/√12

For Uniform(0, 1), E[X] = 1/2 and E[X²] = ∫₀¹ x² dx = 1/3, so Var(X) = 1/3 − 1/4 = 1/12. Stretching to an interval of length b − a multiplies the SD by b − a.

### The exponential is the Poisson's waiting time

If events arrive as a Poisson process with rate λ, "no event in the next t days" means a Poisson(λt) count of 0, with probability e^(−λt). So P(T > t) = e^(−λt): the exponential. Memorylessness follows at once: e^(−λ(s + t)) / e^(−λs) = e^(−λt). It is the continuous version of the geometric distribution (Lesson 13).

### Why the normal is everywhere

The sum of many small independent effects is approximately normal, whatever their own distributions (the central limit theorem, [Lesson 16](../16-lln-and-clt/)). Measurement error and biological traits like flipper length behave like such sums; waiting times don't, which is why they are skewed.

### The Mahalanobis distance

d² = (x − μ)ᵀ Σ⁻¹ (x − μ). With Σ the identity matrix, it is the squared ordinary distance; Σ⁻¹ rescales each direction by its spread and undoes the correlation. For a d-dimensional normal, d² is a sum of d squared independent standard normals, so it follows chi-squared with d degrees of freedom: that's where 39.3%, 86.5% and 98.9% come from (d = 2).

</details>

## Summary

- **Continuous variables have densities.** Probabilities are areas: `cdf` for the left tail, `sf` for the right, `ppf` for percentiles.
- **Uniform:** flat, for "anywhere in an interval". **Normal:** the bell, for measurements and averages; use the 68-95-99.7 rule and z-scores. **Exponential:** waiting times between random events; no memory.
- **Check the model** with a Q-Q plot and tail shares before using it for rare events: mixtures of groups (three penguin species) and clustering (aftershocks) break the simple models.
- **The multivariate normal** is set by a mean vector and a covariance matrix. The Mahalanobis distance finds points that are unusual in combination, which single z-scores miss.

## Further reading

- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press, chapters 5 (uniform, normal, exponential) and 7 (multivariate normal). Free online at [stat110.net](https://stat110.net).
- A. M. Horst, A. P. Hill and K. B. Gorman (2020), *palmerpenguins: Palmer Archipelago (Antarctica) penguin data*, R package. [allisonhorst.github.io/palmerpenguins](https://allisonhorst.github.io/palmerpenguins/). The penguin data.
- P. C. Mahalanobis (1936), "On the generalised distance in statistics", *Proceedings of the National Institute of Sciences of India* 2(1): 49–55. The distance of section 6.
- [U.S. Geological Survey earthquake catalogue](https://earthquake.usgs.gov/earthquakes/search/): the earthquake data.
- [`scipy.stats` documentation](https://docs.scipy.org/doc/scipy/reference/stats.html): every distribution, with the same methods.

## Navigation

← Previous: [M01-13 Discrete distributions](../13-discrete-distributions/) · Next: [M01-15 More distributions for data science](../15-more-distributions/) →
