# t-tests, chi-square, ANOVA

*M01 Statistics & Probability · Part 1: Math · Lesson 24 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/24-t-tests-chi-square-anova/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/24-t-tests-chi-square-anova/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/24-t-tests-chi-square-anova/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/24-t-tests-chi-square-anova/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • **choose the right test** from your question and your data<br>• run **one-sample, two-sample (Welch) and paired t-tests**, and recognise paired designs<br>• test two categorical variables with the **chi-square test of independence**, and read its residuals<br>• compare three or more groups with **one-way ANOVA** and a **post-hoc** test<br>• **check assumptions** (independence, normality, equal spreads, expected counts) and know the alternatives |
| **Before you start** | [Lesson 23: Hypothesis testing fundamentals](../23-hypothesis-testing-fundamentals/) |
| **Time** | about 150 minutes (lesson 60, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The gapminder data is bundled with Plotly; penguins and Titanic download in seconds, with offline fallbacks |

## The picture

![Decision chart: two groups lead to a two-sample or paired t-test, one mean against a fixed value to a one-sample t-test, three or more groups to ANOVA, two categorical variables to a chi-square test.](images/which-test.png)

*Which test do you need? Start from your question, not from a formula.*

## Why it matters

These are the workhorse tests of science and industry: comparing means, comparing groups, relating categories. Choosing the wrong one, especially ignoring a paired design or running many t-tests instead of one ANOVA, can turn a clear result into nothing or noise into a "discovery". And they are all special cases of regression, the foundation of machine learning.

## Intuition

```
  outcome: numbers                               outcome: categories
  ├── 1 group vs a value     -> one-sample t     └── 2 categorical variables -> chi-square
  ├── 2 independent groups   -> Welch's t                (small counts -> Fisher's exact)
  ├── same units twice       -> paired t  (= one-sample t on the differences)
  └── 3+ groups              -> one-way ANOVA, then Tukey's HSD

  ANOVA:      F = variation between group means / variation within groups
  chi-square: sum of (observed - expected)^2 / expected, expected = row total × column total / n
```

**Pairing matters:** life expectancy in 142 countries rose by 1.31 years from 2002 to 2007. The paired t-test gives p ≈ 4 × 10⁻³⁰; a two-sample test on the same numbers gives p = 0.36.

## Definitions

| Term | Definition |
|---|---|
| **one-sample t-test** | compares one group's mean with a fixed value |
| **two-sample t-test** | compares the means of two independent groups; **Welch's** version doesn't assume equal spreads, **Student's** does |
| **paired t-test** | compares two measurements of the same units, through the mean of their differences |
| **chi-square test of independence** | tests whether two categorical variables are related, from a contingency table of counts |
| **expected count** | the count a cell would have under independence: row total × column total / grand total |
| **standardised residual** | (observed − expected) / √expected: which cells drive a chi-square result |
| **Cramér's V** | the strength of association in a table, from 0 (independent) to 1 |
| **Fisher's exact test** | an exact test for 2 × 2 tables, for small expected counts |
| **one-way ANOVA** | tests whether three or more group means are all equal, with F = between-group / within-group variance |
| **η² (eta squared)** | the share of the total variation explained by the groups: ANOVA's effect size |
| **post-hoc test (Tukey's HSD)** | pairwise comparisons after ANOVA that keep the overall error rate at α |
| **Levene's test** | tests whether groups have equal spreads |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| do Gentoos average 5,000 g? | 5,076 g, t = 1.67, p = 0.097: consistent with 5 kg |
| Adelie vs Chinstrap flipper length | −5.9 mm; Student t = −5.97 (df 217), Welch t = −5.78 (df 119.7), p < 10⁻⁷ |
| life expectancy 2002 → 2007 (142 countries) | +1.31 years; paired p ≈ 4 × 10⁻³⁰, unpaired p = 0.36 |
| Titanic class × survival | χ² = 102.9 (df 2), p ≈ 5 × 10⁻²³, Cramér's V = 0.34 (sex × survival: χ² = 263, V = 0.54) |
| penguin body mass by species | F = 344, p ≈ 3 × 10⁻⁸², η² = 0.67; Adelie vs Chinstrap p = 0.88 (Tukey) |
| body mass by island, all penguins vs Adelies only | F = 110 vs F = 0.03 (p = 0.97): islands differ only through species |

<details>
<summary><strong>Optional deep dive: where the formulas come from</strong></summary>

### Why ANOVA's F has an F distribution

Under H₀ with normal data and equal variances, the between-group sum of squares divided by σ² is χ² with k − 1 degrees of freedom, the within-group sum of squares divided by σ² is χ² with n − k, and the two are independent. A ratio of independent χ² variables, each divided by its degrees of freedom, has an F distribution (Lesson 20).

### Why the chi-square statistic is chi-square

Each cell count is roughly normal for large expected counts, so (O − E)/√E is roughly standard normal. Summing their squares gives a χ² variable; the constraints that the row and column totals are fixed remove degrees of freedom, leaving (r − 1)(c − 1). The approximation needs expected counts of about 5 or more.

### One family

With two groups, ANOVA's F equals Student's t². A 2 × 2 chi-square statistic equals the square of the two-proportion z statistic. One-way ANOVA is the F-test of a linear regression on group indicators, with R² = η². The challenge verifies all three: classical tests are special cases of regression models.

### Welch's ANOVA

With weights wᵢ = nᵢ / sᵢ², F = [Σ wᵢ(x̄ᵢ − m)² / (k − 1)] / [1 + 2(k − 2)λ / (k² − 1)], where m is the weighted mean and λ = Σ(1 − wᵢ/Σw)² / (nᵢ − 1). It is to the classic ANOVA what Welch's t-test is to Student's.

</details>

## Summary

- **Choose the test from the question and the data**: one-sample t, Welch's two-sample t, paired t, one-way ANOVA (then Tukey), chi-square (or Fisher's exact).
- **Pairing removes between-unit variation**: a paired t-test is a one-sample t-test on the differences.
- **Chi-square** compares observed with expected counts; residuals show where, Cramér's V how strongly.
- **ANOVA** says "not all means are equal"; a post-hoc test says which. η² measures the effect.
- **Check assumptions**: independence (design), normality of the means (QQ plots, n), equal spreads (prefer Welch), expected counts ≥ 5. Otherwise use Lessons 25 and 27.

## Further reading

- D. Navarro (2019), *Learning Statistics with R*, chapters 12-14 ([free online](https://learningstatisticswithr.com/)). Clear treatment of chi-square, t-tests and ANOVA, with the logic behind each.
- G. W. Snedecor and W. G. Cochran (1989), *Statistical Methods*, 8th ed., Iowa State University Press. The classic reference for these tests.
- B. L. Welch (1951), "On the comparison of several mean values: an alternative approach", *Biometrika* 38(3/4). Welch's ANOVA.
- M. Delacre, D. Lakens and C. Leys (2017), "Why psychologists should by default use Welch's t-test instead of Student's t-test", *International Review of Social Psychology* 30(1).
- Data: [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) (CC0; Gorman, Williams and Fraser, 2014), the Titanic passenger data via seaborn, and [Gapminder](https://www.gapminder.org/) data bundled with Plotly.

## Navigation

← Previous: [M01-23 Hypothesis testing fundamentals](../23-hypothesis-testing-fundamentals/) · Next: [M01-25 Non-parametric tests](../25-non-parametric-tests/) →
