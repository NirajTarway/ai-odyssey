# Multiple comparisons: Bonferroni, false discovery rate and p-hacking

*M01 Statistics & Probability · Part 1: Math · Lesson 26 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/26-multiple-comparisons/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/26-multiple-comparisons/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/26-multiple-comparisons/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/26-multiple-comparisons/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain why running **many tests** produces false discoveries, and compute the **family-wise error rate**<br>• apply the **Bonferroni** and **Holm** corrections, and the **Benjamini-Hochberg** procedure for the **false discovery rate**<br>• choose between FWER and FDR control for confirmation vs screening<br>• recognise **forking paths** and **p-hacking**, and how **pre-registration** prevents them<br>• connect all this to ML: feature selection, many-metric A/B tests and the **winner's curse of hyperparameter search** |
| **Before you start** | [Lesson 23: Hypothesis testing](../23-hypothesis-testing-fundamentals/); [Lesson 24: t-tests, chi-square, ANOVA](../24-t-tests-chi-square-anova/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The tips data is bundled with Plotly; the census data downloads in seconds, with an offline fallback |

## The picture

![Bar chart of 20 p-values, one per jelly-bean colour. Only green falls below the line at 0.05, although no colour has an effect.](images/twenty-jelly-beans.png)

*Test 20 colours of jelly beans that do nothing, and one will probably look "significant" anyway.*

## Why it matters

Test 20 things on pure noise and, at α = 0.05, the chance that at least one looks "significant" is 64%. Genomics screens test 20,000 genes, dashboards track dozens of metrics, and every feature or hyperparameter you try is another comparison. Without a correction, many "discoveries" are noise; with the wrong correction, real effects are thrown away.

## Intuition

```
  m tests, all nulls true:   P(at least one p < 0.05) = 1 - 0.95^m      (m = 20: 64%)

  Bonferroni:  reject if p < alpha / m                       controls P(any false discovery)
  Holm:        sorted p's vs alpha/m, alpha/(m-1), ...      same promise, a little more power
  BH:          largest k with p(k) <= (k/m) q                controls the SHARE of false discoveries
```

**Ten p-values** (0.001, 0.008, 0.012, 0.020, 0.035, 0.041, 0.090, 0.21, 0.48, 0.77): six are below 0.05, one survives Bonferroni and Holm, four survive Benjamini-Hochberg.

## Definitions

| Term | Definition |
|---|---|
| **family of tests** | all the tests whose results are interpreted together (for example, all subgroups or all metrics of one study) |
| **family-wise error rate (FWER)** | the probability of at least one false positive in the family |
| **Bonferroni correction** | test each hypothesis at α / m; controls the FWER under any dependence |
| **Holm's procedure** | step-down Bonferroni: compare the k-th smallest p-value with α / (m − k + 1), stop at the first failure |
| **false discovery rate (FDR)** | the expected share of false discoveries among all discoveries |
| **Benjamini-Hochberg (BH)** | step-up procedure that controls the FDR at q: reject the k smallest, for the largest k with p₍ₖ₎ ≤ (k / m) q |
| **adjusted p-value** | the smallest α (or q) at which that test would be rejected by the procedure |
| **garden of forking paths** | the many analyses that could have been run, so a "significant" result may be one of many hidden comparisons |
| **p-hacking** | trying analyses until one gives p < 0.05, then reporting only that one |
| **pre-registration** | writing down the hypotheses, primary outcome and analysis before seeing the data |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| 20 jelly-bean colours tested on noise | at least one "significant" colour in 66% of 1,000 simulated studies (theory 64%) |
| 200 tests, 20 real effects (d = 0.8, 30 per group) | no correction: 17 real + 9 false discoveries; Bonferroni / Holm: about 5 real, FWER 2%; BH: about 10 real, FDR 4% |
| hours worked by 31 countries of birth vs the US (census) | 7 raw "findings"; only El Salvador (−3.7 hours, p = 0.0001) survives Bonferroni and BH |
| hours by 15 occupations | 12 raw, 11 after Bonferroni, 12 after BH: big real effects survive corrections |
| 72 subgroup tests of tip % | 4 with p < 0.05 (best: women at tables of 4+, p = 0.017), none after correction |
| p-hacking on noise with five common tricks | false-positive rate about 35% instead of 5% |
| best of 50 equally good models on a 500-example validation set | validation 0.84, true accuracy 0.80 |

<details>
<summary><strong>Optional deep dive: why the procedures work</strong></summary>

### Bonferroni

P(any false positive) ≤ Σ P(test i is a false positive) ≤ m × α/m = α, by the union bound, whatever the dependence between the tests. For independent tests the exact FWER is 1 − (1 − α/m)ᵐ, slightly below α.

### Holm

If m₀ hypotheses are true, the first true null to be rejected must face a threshold of at most α/m₀ (at most m − m₀ false nulls can come before it). The chance that any of the m₀ true-null p-values falls below α/m₀ is at most α, so Holm controls the FWER, and its thresholds are never stricter than Bonferroni's.

### Benjamini-Hochberg

For independent (or positively dependent) tests, BH guarantees FDR = (m₀ / m) q ≤ q (Benjamini and Hochberg, 1995; Benjamini and Yekutieli, 2001). When every null is true, any discovery is a false one, so FDR = FWER and BH also controls the FWER at q. Under arbitrary dependence, replace q by q / Σ(1/i) (the Benjamini-Yekutieli procedure, `stats.false_discovery_control(p, method="by")`).

### The winner's curse

The maximum of k noisy estimates is biased upwards: with equal true values and standard error σ, it exceeds them by about σ √(2 ln k) for large k. Selecting a model, a feature or a subgroup by its score and then reporting that same score inherits this bias.

</details>

## Summary

- **Every test is a lottery ticket**: m tests on true nulls give about α × m false positives, and at least one with probability 1 − (1 − α)ᵐ.
- **FWER control** (Bonferroni, Holm) makes any false positive unlikely, at a large cost in power as m grows. Use it for confirmatory claims. Holm is always at least as good as Bonferroni.
- **FDR control** (Benjamini-Hochberg) keeps the share of false discoveries near q and adapts to how much signal there is. Use it for screening and exploration.
- **Corrections remove weak, noise-sized results, not strong ones**: large effects with big samples survive.
- **Hidden comparisons count too**: forking paths, p-hacking and best-of-many model selection inflate false positives even when only one p-value is reported. Pre-register, name one primary outcome, and keep an untouched test set.

## Further reading

- Y. Benjamini and Y. Hochberg (1995), "Controlling the false discovery rate: a practical and powerful approach to multiple testing", *Journal of the Royal Statistical Society B* 57(1).
- S. Holm (1979), "A simple sequentially rejective multiple test procedure", *Scandinavian Journal of Statistics* 6(2).
- J. P. Simmons, L. D. Nelson and U. Simonsohn (2011), "False-positive psychology", *Psychological Science* 22(11).
- A. Gelman and E. Loken (2013), "The garden of forking paths", Columbia University working paper.
- J. P. A. Ioannidis (2005), "Why most published research findings are false", *PLoS Medicine* 2(8).
- Data: the tips data (Bryant and Smith, 1995) bundled with Plotly; the [UCI Adult data set](https://archive.ics.uci.edu/dataset/2/adult) (CC BY 4.0).

## Navigation

← Previous: [M01-25 Non-parametric tests](../25-non-parametric-tests/) · Next: [M01-27 Bootstrapping and permutation tests](../27-bootstrapping-permutation-tests/) →
