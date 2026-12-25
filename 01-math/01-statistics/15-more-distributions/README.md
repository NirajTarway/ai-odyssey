# More distributions for data science: categorical, beta, gamma, log-normal and power laws

*M01 Statistics & Probability · Part 1: Math · Lesson 15 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/15-more-distributions/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/15-more-distributions/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/15-more-distributions/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/15-more-distributions/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • use the **categorical** and **multinomial** distributions, and see how a language model picks its next word<br>• describe uncertainty about a probability with the **beta** distribution, and update it with data<br>• model the time until the k-th event, and positive skewed data, with the **gamma** distribution<br>• recognise **log-normal** data (incomes), and why multiplying effects produces it<br>• spot **power laws** on log-log plots, and see why their means misbehave<br>• choose a distribution for your data, and compare candidates with the **log-likelihood** and **AIC** |
| **Before you start** | [Lesson 13: Discrete distributions](../13-discrete-distributions/) and [Lesson 14: Continuous distributions](../14-continuous-distributions/). [Lesson 4](../04-skewness/) (skewness) and [Lesson 5](../05-kurtosis/) (heavy tails) help |
| **Time** | about 145 minutes (lesson 60, playground 35, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The Shakespeare text (1 MB), the earthquake catalogue (0.6 MB) and the shop data (1 MB) download in seconds, each with an offline fallback; Gapminder comes with Plotly |

## The picture

![Two log-log charts. Shakespeare's word counts fall along a straight line with slope −1.07 against rank; earthquakes become 10 times rarer with each step in magnitude.](images/power-laws.png)

*Shakespeare's words and the world's earthquakes follow the same kind of law: a straight line on a log-log chart.*

## Why it matters

The normal, binomial, Poisson and exponential cover a lot, but real data science keeps meeting four other shapes:

- **Choices among many options**: which word comes next, which product a customer buys, which class an image belongs to. Every classifier and language model outputs a **categorical** distribution.
- **Rates with uncertainty**: "5 of 10 visitors bought" and "500 of 1,000 bought" give the same rate but very different confidence. The **beta** distribution keeps track, and powers Bayesian A/B tests and bandits.
- **Positive, right-skewed quantities**: incomes, prices, durations, claim sizes. **Gamma** and **log-normal** models fit them; the normal gives nonsense (negative incomes).
- **"A few giants and a long tail"**: word frequencies, earthquake energies, city sizes, item popularity. **Power laws** make averages unstable and rare events dominant.

## Intuition

```
  categorical     one roll of a K-sided (loaded) die            the next word after "my"
  multinomial     the counts after n rolls                       letters in 100 random letters
  beta(a, b)      a belief about a probability, on [0, 1]        November's purchase rate
  gamma(k, θ)     the wait for k events; positive skew           time for 5 big earthquakes
  log-normal      the log is normal; from multiplying effects     GDP per person
  power law       straight on a log-log plot; huge outliers       word counts, earthquake energy
```

**Look at the log.** If log x looks like a bell, try a log-normal. If the share of values above x is a straight line against x on log-log axes, try a power law. If neither, and the data is positive and skewed, try a gamma.

## Definitions

| Distribution | Formula | Mean | `scipy.stats` |
|---|---|---|---|
| **Categorical(p₁, ..., p_K)** | P(X = k) = p_k | | `rng.choice(K, p=probs)` |
| **Multinomial(n, p)** | n! / (n₁! ⋯ n_K!) · p₁^n₁ ⋯ p_K^n_K | n p_k for each count | `multinomial(n, p)` |
| **Beta(a, b)** | ∝ p^(a−1) (1 − p)^(b−1) on [0, 1] | a / (a + b) | `beta(a, b)` |
| **Gamma(shape k, scale θ)** | ∝ x^(k−1) e^(−x/θ) for x > 0 | kθ | `gamma(a=k, scale=θ)` |
| **LogNormal(μ, σ)** | ln X ~ Normal(μ, σ) | e^(μ + σ²/2); median e^μ | `lognorm(s=σ, scale=np.exp(μ))` |
| **Pareto (power law)** | P(X > x) = (x / x_min)^(−a) | a x_min / (a − 1), infinite if a ≤ 1 | `pareto(b=a, scale=x_min)` |

| Term | Definition |
|---|---|
| **conjugate update** | Beta(a, b) plus k successes in n trials gives Beta(a + k, b + n − k) |
| **temperature** | reshapes a categorical distribution before sampling: p^(1/T), rescaled |
| **Zipf's law** | in a text, the r-th most common word appears about C / r times: frequency ∝ rank^(−1) |
| **Gutenberg-Richter law** | each step of 1 in magnitude makes earthquakes about 10 times rarer |
| **log-likelihood** | the sum of log densities of the data under a model; higher is better |
| **AIC** | 2 × (number of parameters) − 2 × log-likelihood; lower is better |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| 60 rolls of a fair die, every face exactly 10 times | probability 0.000075, about 1 in 13,400 |
| the word after "my" in Shakespeare | "lord" 11.6%, then heart, life, father...: 1,002 different words |
| November's purchase rate after 10 visits / 1,000 visits | Beta(6, 6): 95% in [0.23, 0.77] / Beta(262, 740): [0.235, 0.289] |
| time for 5 M7+ earthquakes | mean 123 days = 5 × 24.6; SD 61 (gamma: 55) |
| GDP per person, 2007 | skewness 1.21, of the log −0.15; the normal fit gives 18% of countries a negative income |
| Zipf's law in Shakespeare | slope −1.07; 100 words make up 52% of the text; 45% of the vocabulary appears once |
| Gutenberg-Richter | 3,729 earthquakes of M6+, 371 of M7+, 27 of M8+: b = 1.01; the two M9.1 earthquakes released 39% of all the energy |
| best fit for the M7+ waits | gamma (shape 0.66), ahead of the exponential by 47 in AIC |

<details>
<summary><strong>Optional deep dive: where these distributions come from</strong></summary>

### The beta as a conjugate prior

Bayes' rule (Lesson 10) says posterior ∝ prior × likelihood. With a Beta(a, b) prior, p^(a−1)(1 − p)^(b−1), and a binomial likelihood, p^k (1 − p)^(n−k), the product is p^(a+k−1)(1 − p)^(b+n−k−1): another beta. Its many-category version, the **Dirichlet**, does the same for the multinomial.

### The gamma as a sum of exponentials

The time until the k-th event of a Poisson process with rate λ is a sum of k independent exponential waits. Its density is λᵏ t^(k−1) e^(−λt) / (k − 1)!. Allowing any positive k (with Γ(k) instead of (k − 1)!) gives the gamma family. The chi-squared distribution with d degrees of freedom is Gamma(d/2, scale 2).

### The log-normal as a product

If X = X₁ × X₂ × ⋯ × Xₙ for many independent positive factors, then ln X = ln X₁ + ⋯ + ln Xₙ is a sum, approximately normal by the central limit theorem ([Lesson 16](../16-lln-and-clt/)). Growth by percentages (incomes, populations, investments) is multiplicative, so log-normals are common.

### Why power-law means misbehave

For a Pareto with tail exponent a, E[X] = a x_min / (a − 1) for a > 1 and is infinite for a ≤ 1; the variance is infinite for a ≤ 2. Sample means then never settle (exercise 4): the largest value in a sample of n grows like n^(1/a), as fast as the sum itself when a ≤ 1.

</details>

## Summary

- **Categorical / multinomial:** one draw / the counts of n draws from K categories. Language models sample the next word from a categorical distribution.
- **Beta(a, b):** a distribution over a probability; add successes to a and failures to b.
- **Gamma:** the time until the k-th event; a flexible model for positive skewed data.
- **Log-normal:** the log is normal; from multiplying many factors; median e^μ, mean e^(μ + σ²/2).
- **Power laws:** straight lines on log-log plots; heavy tails make means unstable. Log-normals can look similar.
- **Choosing:** start from what the data is, look at the histogram and its log, compare candidates with log-likelihood or AIC, and check the fit where it matters.

## Further reading

- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press, chapters 7 (multinomial) and 8 (beta and gamma). Free online at [stat110.net](https://stat110.net).
- A. Clauset, C. R. Shalizi and M. E. J. Newman (2009), "Power-law distributions in empirical data", *SIAM Review* 51(4): 661–703. How to fit and test power laws properly, and why many claimed ones are log-normal.
- M. E. J. Newman (2005), "Power laws, Pareto distributions and Zipf's law", *Contemporary Physics* 46(5): 323–351. A readable tour of power laws in nature and society.
- D. Russo, B. Van Roy, A. Kazerouni, I. Osband and Z. Wen (2018), "A tutorial on Thompson sampling", *Foundations and Trends in Machine Learning* 11(1): 1–96. The bandit algorithm of the playground and the challenge.
- Data: [Gapminder](https://www.gapminder.org/data/) (via `plotly.express.data.gapminder()`), [tiny Shakespeare](https://github.com/karpathy/char-rnn) (Andrej Karpathy's collection of Shakespeare's plays), the [USGS earthquake catalogue](https://earthquake.usgs.gov/earthquakes/search/) and the [UCI Online Shoppers Purchasing Intention dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).

## Navigation

← Previous: [M01-14 Continuous distributions](../14-continuous-distributions/) · Next: [M01-16 Law of large numbers and the central limit theorem](../16-lln-and-clt/) →
