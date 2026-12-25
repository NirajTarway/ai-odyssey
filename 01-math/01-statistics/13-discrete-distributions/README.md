# Discrete distributions: Bernoulli, binomial, geometric and Poisson

*M01 Statistics & Probability · Part 1: Math · Lesson 13 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/13-discrete-distributions/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/13-discrete-distributions/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/13-discrete-distributions/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/13-discrete-distributions/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • recognise the four most common distributions for counts: **Bernoulli**, **binomial**, **geometric** and **Poisson**<br>• say when each applies, what its parameters mean, and give its mean and variance<br>• compute probabilities with `scipy.stats` (`pmf`, `cdf`, `sf`, `ppf`, `rvs`)<br>• explain why the Poisson is the limit of the binomial for rare events<br>• spot **overdispersion**, the sign that a model's assumptions fail |
| **Before you start** | [Lesson 11: Random variables](../11-random-variables-expectation-variance/) (PMF, CDF, expected value, variance) and [Lesson 9](../09-probability-basics-sets-counting/) (combinations) |
| **Time** | about 130 minutes (lesson 50, playground 35, exercises 45) |
| **Compute** | any laptop or free Google Colab, no GPU. The shop data (1 MB) and the earthquake catalogue (0.6 MB) download in seconds, each with an offline fallback |

## The picture

![Bar chart of buyers per group of 20 website visits, peaking at 3, with the binomial distribution as red dots lying close to every bar.](images/binomial-meets-data.png)

*Real shop visits, in groups of 20. One formula with a single estimated number describes them well.*

## Why it matters

Most data in business and science is **counts**: purchases, clicks, defects, calls, goals, earthquakes, correct predictions. Four named distributions describe most of them, and each comes with ready-made answers: its mean, its spread, and the chance of any outcome.

- **Planning:** how many buyers to expect from 1,000 visitors, how many agents a help desk needs so that 95% of hours are covered.
- **Spotting the unusual:** is today's sales count surprisingly low, or within normal variation? The answer depends on which distribution, and whether its assumptions hold.
- **Machine learning:** a binary classifier predicts a Bernoulli parameter, its loss is the Bernoulli log-likelihood, and the accuracy measured on a test set is a binomial count with its own uncertainty.

## Intuition

**The four distributions answer four questions about repeated chances:**

```
  one trial: success or not?                       Bernoulli(p)     0 or 1
  n trials: how many successes?                    Binomial(n, p)   0, 1, ..., n
  how many trials until the first success?         Geometric(p)     1, 2, 3, ...
  how many events in an hour (no fixed n)?         Poisson(λ)       0, 1, 2, ...
```

**The Poisson is the binomial with many tiny chances.** Split an hour into n slots, each with a chance λ/n of an event. As n grows, Binomial(n, λ/n) becomes Poisson(λ): only the average count λ matters.

**Check the mean against the variance.** For a Poisson they are equal; for a binomial the variance is np(1 − p). When the data's variance is clearly bigger (**overdispersion**), the chance isn't constant or the events aren't independent.

## Definitions

| Distribution | When | P(K = k) | Mean | Variance | `scipy.stats` |
|---|---|---|---|---|---|
| **Bernoulli(p)** | one yes/no trial | p if k = 1, 1 − p if k = 0 | p | p(1 − p) | `bernoulli(p)` |
| **Binomial(n, p)** | successes in n independent trials with the same p | C(n, k) pᵏ (1 − p)ⁿ⁻ᵏ | np | np(1 − p) | `binom(n, p)` |
| **Geometric(p)** | trials until the first success (k = 1, 2, ...) | (1 − p)ᵏ⁻¹ p | 1/p | (1 − p)/p² | `geom(p)` |
| **Poisson(λ)** | events in a fixed interval, independent, constant rate | λᵏ e^(−λ) / k! | λ | λ | `poisson(λ)` |

| Term | Definition |
|---|---|
| **parameter** | a number that fixes which member of a family you mean: n, p or λ |
| **memoryless** | the geometric's property: after any number of failures, the remaining wait has the same distribution as at the start |
| **overdispersion** | more variance than the model allows: usually a changing p or rate, or events that trigger each other |
| **total variation distance** | the largest difference between two distributions' probabilities for any event; used to measure how close the Poisson is to the binomial |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| shop visits ending in a purchase | p = 0.155 (1,908 of 12,330) |
| buyers among 20 visitors | Binomial(20, 0.155): mean 3.1, SD 1.6; P(none) = 0.035 |
| groups of 20 visits from the same period | variance 4.32 instead of 2.62: the purchase rate ranges from 1.6% (Feb) to 25.4% (Nov) |
| visitors until the next purchase | mean 1/p = 6.5; more than 10 visitors 18% of the time |
| horse-kick deaths per Prussian corps per year | λ = 0.61; mean 0.610, variance 0.608 |
| M7+ earthquakes per month, 2000-2024 | mean 1.24, variance 1.49: close to Poisson |
| M6+ earthquakes per week | mean 2.86, variance 6.59: overdispersed by aftershocks (53 in the week of the 2011 Tohoku earthquake) |
| Binomial(n, 3/n) vs Poisson(3) | distance 0.086 at n = 10, 0.0076 at n = 100 |

<details>
<summary><strong>Optional deep dive: where the formulas come from, and what to use when they fail</strong></summary>

### The binomial mean and variance from indicators

Write K = X₁ + ... + Xₙ, where each Xᵢ is a Bernoulli(p) indicator. Linearity gives E[K] = np (Lesson 11). Because the trials are independent, the variances add: Var(K) = n p(1 − p).

### The Poisson limit

With p = λ/n, P(K = k) = C(n, k)(λ/n)ᵏ(1 − λ/n)ⁿ⁻ᵏ. As n → ∞, C(n, k)/nᵏ → 1/k! and (1 − λ/n)ⁿ → e^(−λ) (the compound-interest limit), leaving λᵏ e^(−λ)/k!. Barbour and Hall (1984) showed the total variation distance is never more than p: **a small p**, not a big n, is what makes the approximation good (exercise 4).

### The geometric's lack of memory

P(K > m + j | K > m) = (1 − p)^(m+j) / (1 − p)^m = (1 − p)^j = P(K > j). The past failures cancel out. Its continuous cousin, the exponential distribution, is the waiting time between Poisson events ([Lesson 14](../14-continuous-distributions/)).

### When counts are overdispersed

If the rate λ itself varies (between days, shops or patients), a Poisson whose λ follows a gamma distribution gives the **negative binomial** distribution, with variance λ + λ²/r. If p varies between groups of binomial trials, the **beta-binomial** plays the same role. Both appear with the gamma and beta distributions in [Lesson 15](../15-more-distributions/).

</details>

## Summary

- **Bernoulli(p):** one yes/no trial. **Binomial(n, p):** successes in n independent trials with the same p; mean np, variance np(1 − p).
- **Geometric(p):** trials until the first success; mean 1/p; no memory.
- **Poisson(λ):** events in a fixed interval at a constant rate; mean = variance = λ; the limit of the binomial when p is small.
- `scipy.stats` gives every distribution the same methods: `pmf`, `cdf`, `sf` (P(K > k)), `ppf`, `mean`, `var`, `rvs`.
- **Check the assumptions with the variance**: a changing chance (seasons) or events that trigger each other (aftershocks) make counts overdispersed.

## Further reading

- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press, chapter 4 (Bernoulli, binomial, geometric, Poisson and the Poisson approximation). Free online at [stat110.net](https://stat110.net).
- L. von Bortkiewicz (1898), *Das Gesetz der kleinen Zahlen* (The law of small numbers), Teubner, Leipzig. The horse-kick data.
- C. O. Sakar, S. O. Polat, M. Katircioglu and Y. Kastro (2019), "Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks", *Neural Computing and Applications* 31: 6893–6908. The source of the shop data.
- J. K. Gardner and L. Knopoff (1974), "Is the sequence of earthquakes in Southern California, with aftershocks removed, Poissonian?", *Bulletin of the Seismological Society of America* 64(5): 1363–1367. The question of the challenge, answered with a window method like ours.
- [U.S. Geological Survey earthquake catalogue](https://earthquake.usgs.gov/earthquakes/search/): the data, searchable by time, place and magnitude.

## Navigation

← Previous: [M01-12 Joint, marginal and conditional distributions](../12-joint-marginal-conditional/) · Next: [M01-14 Continuous distributions](../14-continuous-distributions/) →
