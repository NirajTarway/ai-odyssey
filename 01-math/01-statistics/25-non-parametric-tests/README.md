# Non-parametric tests: Mann-Whitney, Wilcoxon, Kruskal-Wallis

*M01 Statistics & Probability · Part 1: Math · Lesson 25 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/25-non-parametric-tests/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/25-non-parametric-tests/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/25-non-parametric-tests/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/25-non-parametric-tests/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • recognise when t-tests and ANOVA struggle: **skew, heavy tails, outliers, small samples, ordinal data**<br>• use **ranks** to build robust tests<br>• run the **Mann-Whitney U**, **Wilcoxon signed-rank** and **Kruskal-Wallis** tests, and say what each really tests<br>• report rank-based effect sizes: **P(X > Y)** and the **Hodges-Lehmann shift**<br>• weigh the **power trade-offs**, and see that the ROC **AUC is a Mann-Whitney statistic** |
| **Before you start** | [Lesson 24: t-tests, chi-square, ANOVA](../24-t-tests-chi-square-anova/); skewness and kurtosis: [Lesson 4](../04-skewness/), [Lesson 5](../05-kurtosis/) |
| **Time** | about 145 minutes (lesson 55, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The tips data is bundled with Plotly and the sleep data is typed in; the census data (exercise 4) downloads in seconds, with an offline fallback |

## The picture

![Restaurant bills on Thursday and Sunday, with one extra Thursday bill of 400 dollars. The title gives the p-values of both tests.](images/one-outlier.png)

*One wrong value can hide a real difference from a t-test. A test based on ranks hardly reacts.*

## Why it matters

Real data are often skewed, heavy-tailed or full of outliers: incomes, response times, purchase amounts, error sizes. A t-test on such data can be swung by a single value. Rank tests keep their promises with little loss of power, and they are everywhere in machine learning: every ROC AUC is a rank statistic.

## Intuition

```
  values:  3.0   8.2   8.2   12.5   47.0   1000.0
  ranks:   1     2.5   2.5   4      5      6        <- the outlier is just "the largest"

  Mann-Whitney:   do one group's ranks tend to be higher?    U / (n1 n2) = P(X > Y)
  Wilcoxon:       rank |differences|; add the positive ranks (paired data)
  Kruskal-Wallis: compare mean ranks across 3+ groups
```

**One outlier:** Thursday bills are lower than Sunday's (Welch p = 0.010, Mann-Whitney p = 0.005). Add a single 200-dollar Thursday table and the t-test's p jumps to 0.80; Mann-Whitney's stays at 0.01.

## Definitions

| Term | Definition |
|---|---|
| **non-parametric test** | a test that doesn't assume a particular distribution (such as the normal) for the data |
| **rank** | a value's position in the sorted data (1 = smallest); ties share the average rank |
| **Mann-Whitney U test** | two independent groups (also called the Wilcoxon rank-sum test); U counts the pairs where group 1's value is larger |
| **probability of superiority** | U / (n₁n₂) = P(X > Y) + ½ P(X = Y): the rank-based effect size, 0.5 when neither group tends to be larger |
| **Hodges-Lehmann shift** | the median of all pairwise differences between the two groups |
| **Wilcoxon signed-rank test** | paired data: rank the absolute differences, compare the positive and negative rank sums |
| **sign test** | paired data: just count the positive vs negative differences (a binomial test) |
| **Kruskal-Wallis test** | three or more groups: compare mean ranks; H is approximately χ² with k − 1 degrees of freedom |
| **Brunner-Munzel test** | a rank test of P(X > Y) = ½ that, unlike Mann-Whitney, allows different spreads |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| Thursday vs Sunday bills | Mann-Whitney p = 0.005 (Welch 0.010); P(Thursday > Sunday) = 0.36; Hodges-Lehmann −3.62 dollars |
| one extra Thursday bill of 60 / 200 dollars | Welch p = 0.053 / 0.80; Mann-Whitney p = 0.010 both times |
| sleep data, drug B vs A (10 patients) | all 9 non-zero differences positive: Wilcoxon p = 0.0039, paired t p = 0.0028; unpaired ≈ 0.07 |
| bills across the four days | Kruskal-Wallis p = 0.015, ANOVA p = 0.042 |
| power with 20 per group (normal / log-normal / Cauchy) | t-test 70% / 16% / 7%, Mann-Whitney 68% / 41% / 36% |
| telling dinners from lunches by the bill | AUC = U / (n₁n₂) = 0.634 |

<details>
<summary><strong>Optional deep dive: where the formulas come from</strong></summary>

### The null distribution of U

If both groups come from the same distribution, every way of assigning the N = n₁ + n₂ ranks to the groups is equally likely. U then has mean n₁n₂/2 and variance n₁n₂(N + 1)/12 (with a correction for ties), and is close to normal for moderate samples; SciPy uses the exact distribution for small samples without ties.

### Asymptotic relative efficiency

For normal data, Mann-Whitney needs about π/3 ≈ 1.05 times as many observations as the t-test for the same power (efficiency 3/π ≈ 0.955). For any distribution its efficiency is at least 0.864, and it can be arbitrarily larger than the t-test's for heavy-tailed data (Hodges and Lehmann, 1956).

### Signed ranks

Under H₀ each of the n non-zero differences is equally likely to be positive or negative, so all 2ⁿ sign patterns are equally likely: W⁺ has mean n(n + 1)/4 and variance n(n + 1)(2n + 1)/24. Exercise 2 enumerates the 512 patterns of the sleep data.

### Kruskal-Wallis

H = 12/(N(N + 1)) Σ Rᵢ²/nᵢ − 3(N + 1) is, up to a constant, the between-group sum of squares of the ranks: one-way ANOVA applied to ranks. Divide by 1 − Σ(t³ − t)/(N³ − N) to correct for ties.

</details>

## Summary

- **Rank tests** replace values by ranks: robust to outliers, skew and heavy tails; usable for ordinal data.
- **Mann-Whitney** (two groups), **Wilcoxon signed-rank** (paired), **Kruskal-Wallis** (three or more groups) are the twins of the two-sample t-test, paired t-test and ANOVA.
- They test whether one group **tends to give larger values** (P(X > Y)), not medians in general; report P(X > Y) or the Hodges-Lehmann shift.
- **Power**: about 95% of the t-test's for normal data, often much more for skewed or heavy-tailed data. When the mean itself matters (totals), use a t-test or a bootstrap.
- **Not assumption-free**: independence is still needed, and Mann-Whitney is upset by unequal spreads (the Brunner-Munzel test fixes that).

## Further reading

- M. Hollander, D. A. Wolfe and E. Chicken (2013), *Nonparametric Statistical Methods*, 3rd ed., Wiley. The standard reference.
- J. L. Hodges and E. L. Lehmann (1956), "The efficiency of some nonparametric competitors of the t-test", *Annals of Mathematical Statistics* 27(2).
- J. Demšar (2006), "Statistical comparisons of classifiers over multiple data sets", *Journal of Machine Learning Research* 7. Wilcoxon and Friedman tests for comparing models.
- E. Brunner and U. Munzel (2000), "The nonparametric Behrens-Fisher problem: asymptotic theory and a small-sample approximation", *Biometrical Journal* 42(1).
- "Student" (1908), "The probable error of a mean", *Biometrika* 6(1), which analysed the sleep data of A. R. Cushny and A. R. Peebles (1905), *Journal of Physiology* 32.
- Data: the tips data (Bryant and Smith, 1995) bundled with Plotly; the sleep data (published numbers, typed in); the [UCI Adult data set](https://archive.ics.uci.edu/dataset/2/adult) (CC BY 4.0).

## Navigation

← Previous: [M01-24 t-tests, chi-square, ANOVA](../24-t-tests-chi-square-anova/) · Next: [M01-26 Multiple comparisons](../26-multiple-comparisons/) →
