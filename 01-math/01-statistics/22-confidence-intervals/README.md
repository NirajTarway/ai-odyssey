# Confidence intervals

*M01 Statistics & Probability · Part 1: Math · Lesson 22 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/22-confidence-intervals/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/22-confidence-intervals/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/22-confidence-intervals/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/22-confidence-intervals/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • build a **confidence interval** for a mean with the t distribution<br>• explain correctly what **"95% confidence"** means, and what it doesn't<br>• control the interval's **width** with the confidence level and n, and **plan a sample size**<br>• build intervals for a **proportion**, and know why the textbook (Wald) formula fails for small samples<br>• compare two groups with an interval for the **difference**, and avoid the overlap trap |
| **Before you start** | [Lesson 20: Sampling and sampling distributions](../20-sampling-sampling-distributions/) and [Lesson 21: Estimation](../21-estimation-mle/) |
| **Time** | about 140 minutes (lesson 55, playground 35, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The tips data is bundled with Plotly; the census data (4 MB) downloads in seconds, with an offline fallback |

## The picture

![100 confidence intervals drawn as horizontal lines around the true mean of 38.58. 92 contain it; 8, in red, miss it.](images/100-intervals.png)

*What "95% confidence" means: the method catches the truth about 95 times in 100. You never know whether yours is a red one.*

## Why it matters

An estimate without an interval hides how much it could be off. Confidence intervals put error bars on every number a sample gives you: a mean, a share, a difference between two groups, a model's accuracy on a test set. They're also the bridge to hypothesis testing (Lesson 23): an interval for a difference that excludes 0 is a "significant" difference.

## Intuition

```
  estimate  ±  multiplier  ×  standard error
  (x̄ or p̂)    (t or z: set by   (s/√n: set by the data
               the confidence)   and the sample size)

  repeat the study 100 times  ──►  about 95 of the 100 intervals contain the truth
                                   (you never know which ones)
```

**The mean tip** in the tips data is 3.00 dollars, with a 95% interval of 2.82 to 3.17 dollars. A planned margin of ±10 cents would need about 735 tables.

## Definitions

| Term | Definition |
|---|---|
| **confidence interval** | a range computed from the sample by a method that captures the true value a chosen share of the time |
| **confidence level** | that share, usually 95% |
| **margin of error** | half the interval's width: multiplier × SE |
| **coverage** | the share of intervals that actually contain the truth (it should equal the confidence level) |
| **t interval** | x̄ ± t* × s/√n, with t* from the t distribution with n − 1 degrees of freedom |
| **Wald interval** | p̂ ± z √(p̂(1 − p̂)/n): the textbook interval for a proportion; unreliable for small n or rare events |
| **Wilson / Agresti-Coull / exact interval** | better intervals for a proportion (exact = Clopper-Pearson, which never covers less than promised) |
| **Welch interval** | an interval for the difference of two means that doesn't assume equal spreads |
| **prediction interval** | a range for one new value, not for the mean: much wider |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| 95% interval for the mean tip (n = 244) | 2.82 to 3.17 dollars; at 99.9%: 2.70 to 3.29 |
| coverage of 95% intervals for the mean age from 5 people | 87% with 1.96, 94% with t's 2.78 |
| Wald coverage for a 5% share from 20 people | 64% (Wilson 93%) |
| smokers vs non-smokers, mean tip | difference +0.02 dollars, interval −0.35 to +0.38 |
| Sunday vs Thursday, mean tip | intervals overlap, but the difference's interval is +0.07 to +0.90 |

<details>
<summary><strong>Optional deep dive: where the formulas come from</strong></summary>

### The pivot

For normal data, T = (x̄ − μ)/(s/√n) follows a t distribution with n − 1 degrees of freedom whatever μ and σ are (Lesson 20). So P(−t* ≤ T ≤ t*) = 0.95, and rearranging the inequality for μ gives P(x̄ − t* s/√n ≤ μ ≤ x̄ + t* s/√n) = 0.95. The probability is about the random x̄ and s, before the data are seen: that's why it describes the method, not the computed interval.

### Wilson's interval

Instead of plugging p̂ into the SE, Wilson (1927) solved |p̂ − p| ≤ z √(p(1 − p)/n) for p, using the true p in the SE. That gives a quadratic in p whose roots are the interval: it pulls the centre towards 1/2 and never leaves [0, 1].

### Intervals and tests

A 95% interval contains exactly the values μ₀ that a two-sided test at the 5% level would not reject (Lesson 23). An interval is a test for every possible value at once, plus a sense of the effect's size.

### Sample size

To get a margin E with confidence multiplier z for a mean: n = (z σ/E)²; for a proportion: n = z² p(1 − p)/E², at most z²/(4E²). Use a pilot study or past data for σ, and p = 0.5 if you know nothing.

</details>

## Summary

- A **confidence interval** is estimate ± multiplier × SE; for means use **t**'s multiplier.
- **"95% confidence"** describes the method: 95% of such intervals contain the truth. A single interval either does or doesn't.
- **Width** grows with confidence and falls like 1/√n; plan n = (z σ/margin)² before collecting data.
- For **proportions** prefer **Wilson**, Agresti-Coull or the exact interval; the Wald formula fails for small n and rare events, and even has "unlucky" sample sizes.
- Compare groups with an interval for the **difference**; overlapping intervals don't mean no difference. Intervals cover only **random** error, never bias.

## Further reading

- G. Cumming (2012), *Understanding the New Statistics: Effect Sizes, Confidence Intervals, and Meta-Analysis*, Routledge. Intervals as a way of thinking, with many pictures.
- L. D. Brown, T. T. Cai and A. DasGupta (2001), "Interval estimation for a binomial proportion", *Statistical Science* 16(2). Why the Wald interval should be retired.
- A. Agresti and B. A. Coull (1998), "Approximate is better than 'exact' for interval estimation of binomial proportions", *The American Statistician* 52(2).
- R. Hoekstra, R. D. Morey, J. N. Rouder and E.-J. Wagenmakers (2014), "Robust misinterpretation of confidence intervals", *Psychonomic Bulletin & Review* 21. How often researchers misread intervals.
- Data: the tips data (Bryant and Smith, 1995) bundled with Plotly, and the [UCI Adult data set](https://archive.ics.uci.edu/dataset/2/adult) (CC BY 4.0).

## Navigation

← Previous: [M01-21 Estimation: bias, variance and maximum likelihood](../21-estimation-mle/) · Next: [M01-23 Hypothesis testing fundamentals](../23-hypothesis-testing-fundamentals/) →
