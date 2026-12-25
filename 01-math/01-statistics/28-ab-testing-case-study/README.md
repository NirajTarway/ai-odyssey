# A/B testing case study

*M01 Statistics & Probability · Part 1: Math · Lesson 28 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/28-ab-testing-case-study/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/28-ab-testing-case-study/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/28-ab-testing-case-study/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/28-ab-testing-case-study/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • **design** an experiment: hypothesis, one primary metric, guardrails, randomisation unit, minimum detectable effect<br>• choose the **sample size** with a power analysis and turn it into a duration in full weeks<br>• run the **sanity checks**: sample ratio mismatch and balance<br>• **analyse** a conversion test (two-proportion z-test, interval for the lift) and a skewed revenue metric<br>• explain why **peeking** inflates false positives, and use **sequential boundaries** if you must stop early<br>• treat **segments** as exploratory and write a **decision** report |
| **Before you start** | [Lesson 23: Hypothesis testing](../23-hypothesis-testing-fundamentals/), [Lesson 24: t-tests, chi-square, ANOVA](../24-t-tests-chi-square-anova/), [Lesson 26: Multiple comparisons](../26-multiple-comparisons/), [Lesson 27: Bootstrapping](../27-bootstrapping-permutation-tests/) |
| **Time** | about 150 minutes (lesson 60, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The experiment is simulated in the notebook, so everything works offline |

## The picture

![Two line charts over 14 days of an A/B test: the measured lift swings from 2.1 down to 0.4 and back to 0.9, and the p-value crosses 0.05 several times.](images/peeking.png)

*Look every day and you can stop on whichever day suits you: the p-value crosses 0.05 again and again.*

## Why it matters

A/B tests decide which product changes, prices and machine learning models reach users. They are simple to run and easy to get wrong: tests stopped at the first good-looking p-value, broken traffic splits, too little data for the effect being chased, and "it only works on mobile" stories. This lesson walks through one experiment from plan to decision, applying the tools of Lessons 23-27.

## Intuition

```
  PLAN       metric, MDE (+1 point at 12%), alpha 0.05, power 80%  ->  17,169 per group  ->  14 days
  CHECK      split 16,812 / 16,822 (SRM p = 0.96), devices balanced
  ANALYSE    11.42% -> 12.32%: +0.90 points, 95% CI +0.21 to +1.59, p = 0.010   (once, on day 14)
  GUARDRAIL  revenue per order unchanged
  DECIDE     ship, and keep monitoring

  PEEKING    checking daily and stopping at p < 0.05: about 23% false positives, not 5%
```

**The dashboard trap:** on day 3 the experiment showed +2.1 points with p = 0.005, more than twice the true lift; on day 8, p = 0.40.

## Definitions

| Term | Definition |
|---|---|
| **A/B test** | a randomised controlled experiment comparing two versions (A: control, B: treatment) |
| **primary metric** | the one outcome, chosen in advance, that decides the test |
| **guardrail metric** | an outcome that must not get worse (revenue per order, crash rate, page speed) |
| **randomisation unit** | what is assigned to a version: a visitor, a session, a city |
| **minimum detectable effect (MDE)** | the smallest effect the test is designed to detect with the chosen power |
| **sample ratio mismatch (SRM)** | group sizes that differ from the planned split by more than chance allows: a sign of a broken experiment |
| **peeking** | checking the result repeatedly and stopping when it looks significant |
| **group sequential design** | a plan with several looks and stricter thresholds that keep the overall false-positive rate at α |
| **Pocock / O'Brien-Fleming boundaries** | a constant threshold at every look / a threshold that is very strict early and close to 1.96 at the end |
| **novelty effect** | users reacting to anything new, so an early lift fades |
| **CUPED** | variance reduction using a pre-experiment covariate (the challenge) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| visitors per group for +0.5 / +1 / +2 points at 12% | 67,496 / 17,169 / 4,438 |
| power of 14 days (16,800 per group) vs 21 days | 79% vs 92% |
| sample ratio mismatch? | 16,812 vs 16,822, p = 0.96 |
| purchase rate, old vs new | 11.42% vs 12.32%: +0.90 points (95% CI +0.21 to +1.59), p = 0.0105 |
| revenue per visitor / per order | +0.33 dollars (p = 0.019) / unchanged (p = 0.66) |
| A/A false positives with 14 daily looks | 22.5% at \|z\| > 1.96; 5.1% at \|z\| > 2.6 |
| lift by device (exploratory) | mobile +0.79 (p = 0.06), desktop +1.15 (p = 0.06); difference p = 0.63 |

<details>
<summary><strong>Optional deep dive: the formulas behind the plan</strong></summary>

### Sample size

Under H₀ the difference of two proportions has SE √(2p̄(1 − p̄)/n); under H₁, √((p₁(1 − p₁) + p₂(1 − p₂))/n). Requiring the test to reject with probability 1 − β gives n = [z₍α/2₎ √(2p̄(1 − p̄)) + z₍β₎ √(p₁(1 − p₁) + p₂(1 − p₂))]² / (p₁ − p₂)².

### Why peeking inflates errors

The z statistics at successive looks form a random walk scaled by √k: under H₀, corr(z_j, z_k) = √(j/k). The chance that such a path leaves the band ±1.96 at least once grows with every look, and goes to 1 with continuous monitoring (the law of the iterated logarithm).

### Sequential boundaries

Choose boundaries c_k so that P(|z_k| ≥ c_k for some k | H₀) = α. Pocock (1977) uses a constant c; O'Brien and Fleming (1979) use c √(K/k). Lan and DeMets' alpha-spending functions allow looks at unplanned times. Always-valid p-values (mixture sequential probability ratio tests) allow continuous monitoring.

### CUPED

With a pre-experiment covariate X, Y − θ(X − E[X]) with θ = cov(X, Y)/var(X) has the same expected difference between groups and variance var(Y)(1 − ρ²) (Deng, Xu, Kohavi and Walker, 2013).

</details>

## Summary

- **Design first**: one primary metric, guardrails, randomisation unit and a minimum detectable effect, all written down before the test.
- **Power analysis** gives the sample size and a duration in full weeks; n grows with 1/effect².
- **Check the split** (SRM) and balance before looking at the outcome.
- **Analyse once** at the planned end, and report the lift with a confidence interval.
- **Peeking** at a fixed 0.05 inflates false positives; use a fixed horizon or a sequential design.
- **Segments are exploratory**: compare them directly, and correct for multiple comparisons.

## Further reading

- R. Kohavi, D. Tang and Y. Xu (2020), *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*, Cambridge University Press.
- A. Deng, Y. Xu, R. Kohavi and T. Walker (2013), "Improving the sensitivity of online controlled experiments by utilizing pre-experiment data", *WSDM '13*.
- S. J. Pocock (1977), "Group sequential methods in the design and analysis of clinical trials", *Biometrika* 64(2); P. C. O'Brien and T. R. Fleming (1979), "A multiple testing procedure for clinical trials", *Biometrics* 35(3).
- A. Fabijan et al. (2019), "Diagnosing sample ratio mismatch in online controlled experiments", *KDD '19*.
- R. Johari, P. Koomen, L. Pekelis and D. Walsh (2017), "Peeking at A/B tests: why it matters, and what to do about it", *KDD '17*.
- Data: simulated in the notebook (an online bookshop's checkout test; made-up visitors with realistic rates).

## Navigation

← Previous: [M01-27 Bootstrapping and permutation tests](../27-bootstrapping-permutation-tests/) · Next: [M01-29 Intro to Bayesian inference](../29-intro-bayesian-inference/) →
