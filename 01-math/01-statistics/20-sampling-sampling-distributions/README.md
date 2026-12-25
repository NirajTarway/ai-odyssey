# Sampling and sampling distributions

*M01 Statistics & Probability · Part 1: Math · Lesson 20 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/20-sampling-sampling-distributions/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/20-sampling-sampling-distributions/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/20-sampling-sampling-distributions/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/20-sampling-sampling-distributions/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell a **population** and its **parameters** from a **sample** and its **statistics**<br>• compare **simple random**, **stratified**, **cluster** and **convenience** sampling<br>• recognise **sampling bias** and **non-response**, and why a bigger sample doesn't fix them<br>• compute the **standard error** σ/√n, with the finite population correction<br>• meet the **chi-square**, **t** and **F** distributions, and check when they work for real data |
| **Before you start** | [Lesson 13](../13-discrete-distributions/) and [Lesson 14](../14-continuous-distributions/) (distributions), [Lesson 16: LLN and CLT](../16-lln-and-clt/) and [Lesson 17: Monte Carlo simulation](../17-monte-carlo-simulation/) |
| **Time** | about 140 minutes (lesson 55, playground 35, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The census data (4 MB) downloads in seconds, with an offline fallback |

## The picture

![Histogram of 2,000 survey estimates of the share earning over 50K, each from 250 people. They form a bell shape around the true share.](images/sampling-distribution.png)

*Run the same survey 2,000 times and each one gives a slightly different answer. The width of this histogram is the standard error.*

## Why it matters

Almost everything in statistics and machine learning is learned from a sample: a poll, a clinical trial, a training set, a test set. A sample can mislead you in two ways: by **chance** (the standard error, which shrinks as the sample grows) and by **bias** (a sample that isn't representative, which doesn't shrink at all). This lesson uses a whole census of 32,561 adults as the population, so every sample can be checked against the truth. The standard error and the t, chi-square and F distributions it introduces are the foundation of the confidence intervals and tests in the next lessons.

## Intuition

```
  population (every person)            parameter, e.g. the true share earning over 50K   0.241
       │  draw a sample of n
       ▼
  sample  ──►  statistic (the sample's share)   0.23, 0.26, 0.24, ... different every time
       │  repeat many times
       ▼
  sampling distribution of the statistic    centre: the parameter (if unbiased)
                                            spread: the standard error  σ/√n
```

**The race** (2,000 samples of 400 people, estimating the share earning over 50K): a simple random sample typically misses by about 0.021; one stratified by household relationship by 0.019; a convenience sample of people working 50+ hours averages 0.43, a bias of about 0.19 that no sample size removes.

## Definitions

| Term | Definition |
|---|---|
| **population / parameter** | everyone you want to know about / a number describing them (μ, σ, p) |
| **sample / statistic** | the people you actually measure / a number computed from them (x̄, s, p̂) |
| **simple random sample** | every group of n people equally likely to be chosen |
| **stratified sample** | split the population into groups (strata) and draw a random sample from each |
| **cluster sample** | pick whole groups (towns, schools) at random and measure everyone in them |
| **convenience sample** | whoever is easy to reach: usually biased |
| **sampling bias / non-response bias** | a systematic error because some people are more likely to be chosen / to reply |
| **sampling distribution** | the distribution of a statistic over all possible samples |
| **standard error (SE)** | the SD of the sampling distribution; σ/√n for a mean |
| **finite population correction** | the factor √((N − n)/(N − 1)) when sampling without replacement |
| **degrees of freedom** | the number of independent pieces of information, e.g. n − 1 for s² |
| **chi-square / t / F** | the sampling distributions of (n − 1)s²/σ², (x̄ − μ)/(s/√n) and s₁²/s₂² for normal data |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| share earning over 50K, mean age, mean hours (the population) | 0.241, 38.6 years, 40.4 hours |
| SE of the share with n = 400: formula vs simulation | 0.0214 vs 0.021 |
| survey where high earners reply 20% of the time, others 60% | estimate 0.10 instead of 0.24, at every sample size |
| P(\|t\| > 1.96) with n = 8 | 0.09, not 0.05; the right cut-off is 2.365 |
| how often \|t\| passes the 95% cut-off for capital gains (skewness 12) with n = 100 | 0.33 instead of 0.05 |

<details>
<summary><strong>Optional deep dive: the formulas</strong></summary>

### Standard error of a mean

For independent draws, Var(x̄) = Var(Σ xᵢ)/n² = nσ²/n² = σ²/n, so SE = σ/√n. Without replacement the draws are slightly negatively correlated and the variance is multiplied by (N − n)/(N − 1), which matters only when n is a sizeable share of N. For a share p, σ = √(p(1 − p)).

### Stratified sampling

With strata of population shares W_h, the estimate Σ W_h x̄_h has variance Σ W_h² S_h² / n_h. Proportional allocation (n_h = nW_h) gives Σ W_h S_h² / n: the **within-stratum** variance only, so strata that differ a lot help most. Neyman allocation (n_h ∝ W_h S_h) gives (Σ W_h S_h)²/n, the smallest possible.

### The chi-square, t and F distributions

If x₁, ..., xₙ are normal, x̄ and s² are independent, (n − 1)s²/σ² follows a chi-square with n − 1 degrees of freedom, and (x̄ − μ)/(s/√n) = Z/√(χ²/(n − 1)) follows a t with n − 1 degrees of freedom (Gosset, writing as "Student", 1908). The ratio of two independent chi-squares, each divided by its degrees of freedom, follows an F distribution.

### Cochran's rule

For skewed populations, the normal approximation for x̄ is usually adequate when n > 25 G₁², where G₁ is the population skewness (Cochran, 1977). For capital gains (G₁ ≈ 12) that's about 3,600; the exercises' challenge checks it.

</details>

## Summary

- A **statistic** from a sample estimates a population **parameter**, with two kinds of error: **random** (the standard error) and **systematic** (bias).
- **Random sampling** makes estimates unbiased; **stratification** reduces their SE; **convenience samples** and **non-response** create bias that **no sample size fixes**. Weighting fixes only the bias that its variables explain.
- The **standard error** of a mean is σ/√n: four times the sample halves it.
- From normal data come the **chi-square**, **t** and **F** distributions. With an estimated SD and small n, use t's cut-offs, not 1.96. For very skewed data, these formulas need large samples.

## Further reading

- W. G. Cochran (1977), *Sampling Techniques*, 3rd edition, Wiley. The classic on survey sampling, including stratification and Neyman allocation.
- S. L. Lohr (2021), *Sampling: Design and Analysis*, 3rd edition, CRC Press. A modern, readable textbook.
- D. Freedman, R. Pisani and R. Purves (2007), *Statistics*, 4th edition, Norton, chapters 19-23. Sampling and the standard error, without heavy maths, including the *Literary Digest* poll.
- "Student" (1908), "The probable error of a mean", *Biometrika* 6. The paper that introduced the t distribution.
- Data: the [UCI Adult data set](https://archive.ics.uci.edu/dataset/2/adult) (B. Becker and R. Kohavi, 1996, from the 1994 US Census; CC BY 4.0).

## Navigation

← Previous: [M01-19 Entropy, cross-entropy and KL divergence (optional)](../19-entropy-cross-entropy-kl/) · Next: [M01-21 Estimation: bias, variance and maximum likelihood](../21-estimation-mle/) →
