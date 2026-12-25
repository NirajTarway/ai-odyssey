# Hypothesis testing fundamentals

*M01 Statistics & Probability · Part 1: Math · Lesson 23 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/23-hypothesis-testing-fundamentals/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/23-hypothesis-testing-fundamentals/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/23-hypothesis-testing-fundamentals/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/23-hypothesis-testing-fundamentals/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • turn a question into a **null** and an **alternative hypothesis**<br>• build the "no difference" world by **shuffling**, and compute a **test statistic** and a **p-value**<br>• say correctly what a p-value **means**, and what it doesn't<br>• make decisions with a **significance level**, and recognise **Type I and Type II errors**<br>• compute **power** and plan a **sample size**<br>• avoid **p-hacking**, peeking and confusing statistical with practical significance |
| **Before you start** | [Lesson 20: Sampling and sampling distributions](../20-sampling-sampling-distributions/) and [Lesson 22: Confidence intervals](../22-confidence-intervals/) |
| **Time** | about 150 minutes (lesson 60, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The tips data is bundled with Plotly; the census data (4 MB) downloads in seconds, with an offline fallback |

## The picture

![Histogram of 10,000 differences obtained by shuffling the group labels, centred on 0. The observed difference, +0.39, lies well inside; 63% of the shuffles are at least as large.](images/shuffling.png)

*Could chance alone produce the difference you see? Shuffle the labels 10,000 times and look. Here: easily.*

## Why it matters

Every "is B better than A?" question, from a drug trial to an A/B test to a model comparison, is answered with a hypothesis test. Used well, a test keeps you from chasing noise. Misused (misread p-values, many tests, peeking, tiny effects in huge samples), it produces confident nonsense. This lesson is about both.

## Intuition

```
  H0: no difference          observed difference ──►  how surprising is it, if H0 were true?

  shuffle the labels 10,000 times  ──►  the differences chance alone produces
  p-value = share of shuffles at least as extreme as the observed difference

                       H0 true              H1 true
  reject H0         Type I error (α)     correct (power)
  don't reject      correct              Type II error (β)
```

**Do smokers tip differently?** Smokers' mean tip is 16.3% of the bill, non-smokers' 15.9%. Shuffling the labels gives a difference at least that large 63% of the time (Welch's t-test: p = 0.68): no evidence of a difference. But the study could reliably detect only a gap of about 2.5 to 3 points or more.

## Definitions

| Term | Definition |
|---|---|
| **null hypothesis H₀** | the "nothing going on" claim the test tries to find evidence against |
| **alternative hypothesis H₁** | what you conclude if the evidence is strong enough; **two-sided** if either direction counts |
| **test statistic** | a number that measures how far the data are from what H₀ predicts (a difference in means, a t value) |
| **p-value** | P(a test statistic at least as extreme as observed, if H₀ is true). Not P(H₀ is true) |
| **significance level α** | the false-alarm rate you accept, fixed in advance (usually 0.05) |
| **Type I error** | rejecting a true H₀ (false positive); probability α |
| **Type II error** | not rejecting a false H₀ (false negative); probability β |
| **power** | 1 − β: the probability of detecting an effect that is real |
| **Cohen's d** | an effect size: difference in means ÷ standard deviation (0.2 small, 0.5 medium, 0.8 large) |
| **permutation test** | a test that builds H₀'s distribution by shuffling group labels |
| **Welch's t-test** | the standard test for two means, without assuming equal spreads |
| **p-hacking** | testing many things (or stopping, dropping or switching tests) until something is significant |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| smokers vs non-smokers, tip % | +0.39 points; permutation p = 0.63, Welch p = 0.68, 95% CI −1.48 to +2.25 |
| dinner vs lunch, total bill | +3.63 dollars; t = 3.1, p = 0.002, 95% CI +1.33 to +5.93 |
| power for census hours, men vs women (d = 0.5) | 18% with 10 per group, 35% with 20, 88% with 80 |
| people per group for 80% power at d = 0.5 | 63 (and about 586 tables per group to detect a 1-point tip % difference) |
| at least one "significant" result among 20 tests of noise | about 64% |
| significant results that are false, if 10% of ideas are real and power is 35% | 56% |
| men − women, years of education (32,561 people) | +0.07 years, p = 0.02: significant, and trivial |

<details>
<summary><strong>Optional deep dive: where the formulas come from</strong></summary>

### Welch's t-test

t = (x̄₁ − x̄₂) / √(s₁²/n₁ + s₂²/n₂). Under H₀, t approximately follows a t distribution whose degrees of freedom come from the Welch-Satterthwaite formula ν ≈ (s₁²/n₁ + s₂²/n₂)² / [(s₁²/n₁)²/(n₁ − 1) + (s₂²/n₂)²/(n₂ − 1)]. With equal spreads and sizes it matches the classic pooled t-test; otherwise it is safer.

### Why p-values are uniform under H₀

If the test statistic T has a continuous distribution under H₀, then p = P(T ≥ t_obs) = 1 − F(t_obs), and F(T) is uniform on [0, 1] (the probability integral transform). So P(p ≤ α) = α: exactly the Type I error rate.

### The power formula

With n per group, the test statistic for a true effect d is roughly normal with mean d√(n/2) and SD 1. Power = P(Z > z₁₋α/₂ − d√(n/2)) + P(Z < −z₁₋α/₂ − d√(n/2)). Setting this to 1 − β and ignoring the tiny second term gives n = 2((z₁₋α/₂ + z₁₋β)/d)².

### How much is a significant result worth?

By Bayes' theorem, with a share π of real effects, P(no effect | significant) = (1 − π)α / [(1 − π)α + π · power]. With π = 0.1, α = 0.05 and power 0.35, that's 56%.

</details>

## Summary

- A test compares **H₀** (no effect) with **H₁** through a **test statistic** whose distribution under H₀ is known, by shuffling or by a formula.
- The **p-value** is P(data at least this extreme | H₀). It is **not** P(H₀ | data); under H₀, p-values are uniform.
- Fix **α** in advance. Rejecting a true H₀ is a **Type I error**; missing a real effect is a **Type II error**.
- **Power** grows with the effect size, n and α. Plan n before collecting data, and treat significant results from small studies with suspicion: they exaggerate effects.
- Report **effect sizes with confidence intervals**. Beware many tests, peeking and huge samples: "significant" means detectable, not important.

## Further reading

- R. L. Wasserstein and N. A. Lazar (2016), "The ASA statement on p-values: context, process, and purpose", *The American Statistician* 70(2). Six principles every analyst should know.
- J. P. A. Ioannidis (2005), "Why most published research findings are false", *PLoS Medicine* 2(8). The base-rate argument of section 9.
- J. P. Simmons, L. D. Nelson and U. Simonsohn (2011), "False-positive psychology", *Psychological Science* 22(11). How flexible analyses produce false discoveries.
- A. Gelman and J. Carlin (2014), "Beyond power calculations: assessing Type S (sign) and Type M (magnitude) errors", *Perspectives on Psychological Science* 9(6). The winner's curse of the challenge.
- J. Cohen (1988), *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed., Erlbaum. The origin of d = 0.2, 0.5 and 0.8.
- Data: the tips data (Bryant and Smith, 1995) bundled with Plotly, and the [UCI Adult data set](https://archive.ics.uci.edu/dataset/2/adult) (CC BY 4.0).

## Navigation

← Previous: [M01-22 Confidence intervals](../22-confidence-intervals/) · Next: [M01-24 t-tests, chi-square and ANOVA](../24-t-tests-chi-square-anova/) →
