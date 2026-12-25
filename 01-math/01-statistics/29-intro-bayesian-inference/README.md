# Intro to Bayesian inference (optional)

*M01 Statistics & Probability · Part 1: Math · Lesson 29 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/29-intro-bayesian-inference/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/29-intro-bayesian-inference/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/29-intro-bayesian-inference/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/29-intro-bayesian-inference/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • treat an unknown rate as uncertain and update beliefs with data: **prior × likelihood → posterior**<br>• compute a posterior on a **grid**, and with the **Beta-Binomial** shortcut<br>• judge how much the **prior** matters, and use it to **shrink** noisy estimates<br>• read a **credible interval** and compare it with a confidence interval<br>• answer an A/B question with **P(B better)**, the lift's posterior and the **expected loss**<br>• make **predictions** that include the uncertainty about the rate |
| **Before you start** | [Lesson 10: Conditional probability and Bayes' theorem](../10-conditional-probability-bayes/), [Lesson 14: Continuous distributions](../14-continuous-distributions/), [Lesson 22: Confidence intervals](../22-confidence-intervals/), [Lesson 28: A/B testing](../28-ab-testing-case-study/) |
| **Time** | about 145 minutes (lesson 55, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The Online Shoppers data (a 1 MB zip from the UCI repository) downloads in seconds; with no internet the notebooks simulate it |

This lesson is **optional**: nothing later in the course depends on it, but Bayesian ideas (priors as regularisation, smoothing, Thompson sampling, Bayesian optimisation) appear throughout machine learning.

## The picture

![Three curves for a purchase rate: a wide, flat prior, the likelihood of 3 purchases in 184 visits, and the posterior between them, peaking near 2%.](images/updating-a-belief.png)

*Start with a vague belief, add 3 purchases in 184 visits, and get an updated belief with its uncertainty.*

## Why it matters

Statistics so far answered "how surprising is this data if nothing is going on?". Decision-makers usually ask something else: "given the data, how likely is it that B is better, and by how much?". Bayesian inference answers that directly, at the price of stating a prior. It also handles small samples gracefully: February's 3 purchases in 184 visits get a sensible interval where the textbook formula goes below zero.

## Intuition

```
  prior      Beta(2, 12)        "rates around 5-15% are plausible; worth 14 visits"
+ data       3 of 184 visits    (February)
= posterior  Beta(5, 193)       mean 2.53%, 95% credible interval 0.83% to 5.12%

  posterior mean = weighted average of the data rate (weight n) and the prior mean (weight a + b)
```

**More data, less prior:** in November (760 of 2,998 visits) a flat, a weak and an informed prior all give about 25.3%.

## Definitions

| Term | Definition |
|---|---|
| **prior** | a probability distribution describing what is believed about a parameter before the data |
| **likelihood** | how probable the observed data is for each value of the parameter |
| **posterior** | the updated distribution: prior × likelihood, rescaled to area 1 |
| **conjugate prior** | a prior whose posterior is in the same family: Beta prior + binomial data → Beta posterior |
| **pseudo-counts** | the reading of Beta(a, b) as a imagined successes and b imagined failures |
| **credible interval** | an interval containing the parameter with the stated probability, given the data and the prior |
| **highest-density interval** | the narrowest credible interval with the stated probability |
| **shrinkage** | pulling noisy group estimates towards the overall average; **empirical Bayes** fits the prior to the groups |
| **posterior predictive** | the distribution of future data, averaged over the posterior (beta-binomial for a Beta posterior) |
| **expected loss** | the average amount lost by a decision if it turns out wrong, weighted by the posterior |
| **Thompson sampling** | a bandit strategy: draw from each option's posterior and choose the highest draw (the challenge) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| February, 3 of 184 visits: Wald 95% CI | −0.20% to 3.46% (below zero!) |
| February posterior, Beta(2, 12) prior | Beta(5, 193): mean 2.53%, 95% credible interval 0.83% to 5.12%; P(rate < 3%) = 0.71 |
| February posterior mean with a flat / weak / informed prior | 2.15% / 2.53% / 4.38% |
| exact coverage at n = 10, rate 2%: flat-prior credible vs Wald | 82% vs 18% |
| lesson 28 experiment: P(new better than old) | 0.995; lift +0.90 points (95% credible interval +0.21 to +1.59) |
| P(lift > 1 point) / P(relative lift > 5%) | 0.39 / 0.82 |
| expected loss of shipping / of not shipping | 0.0006 / 0.90 points |
| P(5 or more purchases in 100 visits): predictive vs plug-in | 14.7% vs 11.0% |
| A/A tests stopped at the first day with P(B better) > 0.95 | about 19-20%, not 5% (playground section 7, exercise 4) |

<details>
<summary><strong>Optional deep dive: the formulas</strong></summary>

### Bayes' theorem for a parameter

p(θ | data) = p(data | θ) p(θ) / p(data), with p(data) = ∫ p(data | θ) p(θ) dθ. The denominator doesn't depend on θ, so posterior ∝ likelihood × prior.

### Beta-Binomial

With a Beta(a, b) prior, density ∝ θ^(a−1) (1 − θ)^(b−1), and k successes in n trials, likelihood ∝ θ^k (1 − θ)^(n−k), the posterior ∝ θ^(a+k−1) (1 − θ)^(b+n−k−1): Beta(a + k, b + n − k). Its mean (a + k)/(a + b + n) = w · k/n + (1 − w) · a/(a + b), with w = n/(a + b + n).

### Posterior predictive

For m future trials, P(j successes) = C(m, j) B(a′ + j, b′ + m − j) / B(a′, b′), the beta-binomial distribution with the posterior's a′, b′. Its variance exceeds the binomial's by the factor (a′ + b′ + m)/(a′ + b′ + 1).

### P(B better) and expected loss

P(θ_B > θ_A) = ∫ f_B(θ) F_A(θ) dθ, usually estimated by drawing from both posteriors. The expected loss of choosing B is E[max(θ_A − θ_B, 0)].

### Priors in machine learning

Maximum a posteriori (MAP) estimation with a normal prior on the weights is ridge (L2) regression; with a Laplace prior, Lasso (L1). Laplace (add-one) smoothing is the posterior mean under a Beta(1, 1) prior.

</details>

## Summary

- **Posterior ∝ prior × likelihood**: Bayesian inference updates beliefs about a parameter with data.
- **Beta(a, b) prior + k of n → Beta(a + k, b + n − k)**: the prior is worth a + b observations.
- **The prior matters with little data** and fades with a lot; informed priors **shrink** noisy estimates.
- **Credible intervals** make the probability statement people want; with flat priors and enough data they match confidence intervals numerically.
- **Bayesian A/B testing** reports P(B better), the lift's distribution and the expected loss; it does **not** make peeking safe.
- **Predictions** should average over the posterior; plugging in a point estimate is overconfident.

## Further reading

- A. Gelman, J. B. Carlin, H. S. Stern, D. B. Dunson, A. Vehtari and D. B. Rubin (2013), *Bayesian Data Analysis*, 3rd edition, CRC Press (free PDF on the authors' site).
- R. McElreath (2020), *Statistical Rethinking*, 2nd edition, CRC Press (grid approximation is its starting point).
- A. B. Downey (2021), *Think Bayes*, 2nd edition, O'Reilly (free online, Python).
- D. Russo, B. Van Roy, A. Kazerouni, I. Osband and Z. Wen (2018), "A tutorial on Thompson sampling", *Foundations and Trends in Machine Learning* 11(1).
- Data: C. O. Sakar, S. O. Polat, M. Katircioglu and Y. Kastro (2019), "Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks", *Neural Computing and Applications* 31; [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), UCI Machine Learning Repository (CC BY 4.0). The A/B experiment is lesson 28's simulation.

## Navigation

← Previous: [M01-28 A/B testing case study](../28-ab-testing-case-study/) · Next: [M02 Linear algebra](../../02-linear-algebra/) →
