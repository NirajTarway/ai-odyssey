# Bootstrapping and permutation tests

*M01 Statistics & Probability · Part 1: Math · Lesson 27 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/27-bootstrapping-permutation-tests/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/27-bootstrapping-permutation-tests/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/27-bootstrapping-permutation-tests/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/27-bootstrapping-permutation-tests/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • estimate the uncertainty of **any statistic** without a formula, using the **bootstrap**<br>• build bootstrap **confidence intervals** (percentile and BCa) and check how well they keep their promise<br>• run **permutation tests** by shuffling labels, with any test statistic<br>• recognise when resampling **fails**: tiny samples, dependent data, extremes like the maximum<br>• connect resampling to ML: **bagging**, out-of-bag error, intervals for model scores, **paired** model comparisons and **permutation importance** |
| **Before you start** | [Lesson 22: Confidence intervals](../22-confidence-intervals/); [Lesson 23: Hypothesis testing](../23-hypothesis-testing-fundamentals/) |
| **Time** | about 145 minutes (lesson 55, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The Ames house sales (1 MB) download in seconds via scikit-learn, with an offline fallback |

## The picture

![Two histograms of 10,000 bootstrap results for house prices: the means form a smooth bell shape, the medians a jagged one. The middle 95% is shaded.](images/bootstrap.png)

*No formula for the uncertainty of a median? Resample your data 10,000 times and look at the spread.*

## Why it matters

Formulas for standard errors exist only for a few statistics, and they lean on assumptions. Resampling needs only a computer: the same few lines give an interval for a median, a percentile, a correlation or a model's AUC, and a test for any difference you can compute. Random forests, out-of-bag error, model-score intervals and permutation importance are all built on these two ideas.

## Intuition

```
  BOOTSTRAP (how uncertain is my estimate?)
  sample:      150  162  165  180  ...  373  385        24 prices
  resample:    draw 24 WITH replacement, compute the median     -> repeat 10,000 times
  SE = SD of the 10,000 medians;  95% CI = their 2.5th to 97.5th percentiles

  PERMUTATION TEST (could this difference be chance?)
  pool both groups, shuffle the labels WITHOUT replacement, recompute the difference  -> repeat
  p-value = share of shuffles at least as extreme as the real difference
```

**Veenker's 24 sales:** median 250 thousand dollars, bootstrap SE about 21, 95% interval about 194 to 280. Against Clear Creek's 44 sales, the median is 53 thousand higher, and 2-3% of label shuffles produce a difference that large.

## Definitions

| Term | Definition |
|---|---|
| **bootstrap** | estimating a statistic's sampling variability by recomputing it on many resamples of the data drawn with replacement |
| **resample** | a sample of the same size as the data, drawn from the data with replacement |
| **bootstrap replicate** | the statistic computed on one resample |
| **bootstrap standard error** | the SD of the bootstrap replicates |
| **percentile interval** | the middle 95% (2.5th to 97.5th percentiles) of the bootstrap replicates |
| **BCa interval** | bias-corrected and accelerated percentile interval; SciPy's default in `stats.bootstrap` |
| **permutation test** | a test that builds the null distribution by recomputing the statistic on many random relabellings of the data |
| **exchangeability** | the assumption that, under H₀, every assignment of labels to the observations is equally likely |
| **paired bootstrap** | resampling matched units (such as test examples scored by two models) together, to compare them |
| **out-of-bag (OOB)** | the rows left out of a bootstrap resample, about 36.8% of them |
| **permutation importance** | how much a model's score drops when one feature's values are shuffled |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| Veenker (24 sales): uncertainty of the mean and the median | SE of the mean about 13 (formula s/√n: 13.4); SE of the median about 21 |
| 95% intervals for Veenker | mean: t 221-276, bootstrap 223-274; median: bootstrap 194-280 |
| do bootstrap intervals for the mean cover 95%? (city as population) | about 85% at n = 10, 92% at n = 25, 93% at n = 100 |
| Veenker vs Clear Creek | medians +53 (permutation p ≈ 0.02-0.03), means +40 (permutation p 0.01, Welch 0.014) |
| bootstrap interval for the difference in medians | about −12 to +86: borderline, unlike the means (+11 to +70) |
| resamples containing the sample maximum | 64% (theory 1 − (1 − 1/24)²⁴) |
| rows left out of each bootstrap resample | 36.8% for large n |

<details>
<summary><strong>Optional deep dive: why the bootstrap works, and when it doesn't</strong></summary>

### The plug-in principle

A statistic's sampling distribution depends on the unknown population distribution F. The bootstrap replaces F by the empirical distribution F̂ of the sample (each observation with probability 1/n) and computes the sampling distribution under F̂ by simulation. For smooth statistics such as means, medians and correlations, the bootstrap distribution of θ̂* − θ̂ approximates that of θ̂ − θ as n grows (Efron, 1979; Bickel and Freedman, 1981).

### Why 36.8%

A given row is missed by one draw with probability 1 − 1/n, and by all n draws with probability (1 − 1/n)ⁿ → 1/e ≈ 0.368.

### BCa

The BCa interval reads the bootstrap percentiles at adjusted levels Φ(z₀ + (z₀ + z_α)/(1 − a(z₀ + z_α))), where z₀ corrects for median bias in the bootstrap distribution and the acceleration a (estimated by the jackknife) corrects for the standard error changing with the parameter. It is second-order accurate, where the percentile interval is first-order.

### Exact permutation tests

With group sizes n₁ and n₂ there are C(n₁ + n₂, n₁) relabellings; when H₀ makes them equally likely, the share at least as extreme as the observed one is an exact p-value. Random shuffles estimate it; adding 1 to the numerator and denominator keeps the test valid with a finite number of shuffles.

### Failures

The bootstrap is inconsistent for the sample maximum (a non-smooth statistic at the edge of the support), for heavy-tailed means with infinite variance and, without modification, for dependent data. Block bootstraps and subsampling repair some of these cases.

</details>

## Summary

- **The bootstrap** resamples the data with replacement to estimate the sampling variability of **any statistic**: the SE is the SD of the replicates, intervals come from their percentiles (or BCa).
- **It matches the formulas** where they exist and works where they don't; **it is not magic**: small samples, dependent data and extremes break it.
- **Permutation tests** shuffle labels without replacement to simulate H₀, with any statistic; they assume the labels are exchangeable under H₀.
- **Resample the right unit**: whole houses for a correlation, whole people for repeated measurements, matched test examples for comparing two models.
- **In ML**: bagging and random forests, out-of-bag error, score intervals, paired model comparisons and permutation importance are all resampling.

## Further reading

- B. Efron (1979), "Bootstrap methods: another look at the jackknife", *Annals of Statistics* 7(1).
- B. Efron and R. J. Tibshirani (1993), *An Introduction to the Bootstrap*, Chapman & Hall.
- T. Hesterberg (2015), "What teachers should know about the bootstrap", *The American Statistician* 69(4).
- P. Good (2005), *Permutation, Parametric and Bootstrap Tests of Hypotheses*, 3rd ed., Springer.
- L. Breiman (1996), "Bagging predictors", *Machine Learning* 24(2).
- Data: the Ames house sales (D. De Cock, 2011, "Ames, Iowa: alternative to the Boston housing data as an end of semester regression project", *Journal of Statistics Education* 19(3)), via OpenML.

## Navigation

← Previous: [M01-26 Multiple comparisons](../26-multiple-comparisons/) · Next: [M01-28 A/B testing case study](../28-ab-testing-case-study/) →
