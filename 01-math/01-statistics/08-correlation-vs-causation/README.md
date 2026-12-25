# Correlation vs causation: confounding and Simpson's paradox

*M01 Statistics & Probability · Part 1: Math · Lesson 8 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/08-correlation-vs-causation/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/08-correlation-vs-causation/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/08-correlation-vs-causation/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/08-correlation-vs-causation/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • name the four non-causal reasons for a correlation: confounder, reverse causation, shared trend or coincidence, selection<br>• control for a confounder by comparing within groups (and with a partial correlation)<br>• recognise Simpson's paradox and decide which comparison is fair (Berkeley admissions, kidney stones)<br>• explain why randomised experiments break confounding |
| **Before you start** | [Lesson 7: Covariance and correlation](../07-covariance-correlation/) |
| **Time** | about 100 minutes (lesson 45, playground 25, exercises 30) |
| **Compute** | any laptop or free Google Colab, no GPU. Gapminder is bundled with Plotly and the two classic tables are typed in; the student data downloads in a second, with an offline fallback |

## The picture

![Scatter plot of test scores and school grades. Among all applicants there is no pattern; among the admitted, above a diagonal line, higher scores go with lower grades.](images/selection-creates-correlation.png)

*Among all applicants, grades and scores are unrelated. Look only at those admitted, and a negative link appears from nowhere.*

## Why it matters

"People who do X are more likely to have Y" is one of the most common sentences in news, business reports and research. Often it's quietly read as "doing X causes Y", and decisions follow: change X, get Y. When the correlation has another cause, those decisions fail, or backfire.

- **Medicine:** in observational data a helpful treatment can look harmful, because the sickest patients get it.
- **Fairness:** UC Berkeley's 1973 admissions looked biased against women overall (44.5% of men admitted vs 30.4% of women), yet women did as well or better in most departments.
- **Machine learning:** models learn correlations. A model trained on hospital data once learned that asthma **lowers** the risk of dying from pneumonia, because asthmatic patients were sent straight to intensive care.

## Intuition

Four ways X and Y can be correlated without X causing Y:

```
  confounder              reverse causation        shared trend / chance     selection
       Z                                                                     (only cases that
      / \                  X  <----  Y              X: ///   Y: ///           passed a filter
     v   v                                          (both rise over time)     are in the data)
     X   Y
  hot weather ->          low grades ->             Japan's lifespan and      admitted students:
  ice cream, drownings    extra support             Brazil's population       test score vs grades
```

**Simpson's paradox:** a trend in the whole dataset can **reverse** inside every group, when the groups differ in size and in their starting point. The overall number is a weighted average, and the weights (where people applied, which patients got which treatment) can swamp a consistent difference.

## Definitions

| Term | Definition |
|---|---|
| **confounder** | a variable that influences both X and Y, creating (or hiding, or reversing) a correlation between them |
| **controlling for** Z | comparing X and Y only among cases with similar values of Z (stratifying), or removing the part of each that Z explains (**partial correlation**) |
| **reverse causation** | Y causes X, not the other way round. Timing is the first clue: a cause comes before its effect |
| **spurious correlation** | a correlation from shared trends or pure chance. Check the changes, not the levels, for time series |
| **selection bias** | the data only contains cases that passed a filter that depends on X and Y, which creates patterns (Berkson's paradox, survivorship) |
| **Simpson's paradox** | a trend that reverses (or disappears) when the data is split into groups |
| **standardisation** | comparing groups as if they had the same mix of a confounder: apply each group's rates within strata to a common mix |
| **randomised experiment** | the treatment is assigned by chance, so on average it is unrelated to every confounder, measured or not |

### The two Simpson's paradoxes in this lesson

| | Overall | Within groups | Standardised (same mix for both) |
|---|---|---|---|
| **Berkeley 1973** (admission rate) | men 44.5%, women 30.4% | women higher in 4 of 6 departments | men 38.7%, women 43.0% |
| **Kidney stones 1986** (success rate) | A 78.0%, B 82.6% | A better for small (93% vs 87%) and large stones (73% vs 69%) | A 83.3%, B 77.9% |

**Which numbers should you trust?** It depends on how the data was produced. Department and stone size come **before** the outcome and influence both who ends up where and the outcome, so they're confounders: split by them. Never split by something the treatment itself changes (a **mediator**, such as the length of hospital stay), or you can create a paradox where none exists.

### Is it causal? A checklist

1. Could a **confounder** drive both? What happens when you compare within groups of it?
2. Which came **first**? Could Y cause X?
3. Are both **trending** over time? Do the changes correlate too? Is the sample big enough to rule out chance?
4. **Who is missing** from the data, and why?
5. Was the "treatment" **randomly assigned**? If yes, a clear difference is probably causal.

<details>
<summary><strong>Optional deep dive: causal diagrams, colliders and natural experiments</strong></summary>

### Causal diagrams (DAGs)

Researchers draw their assumptions as **directed acyclic graphs**: an arrow from A to B means "A influences B". The diagram tells you what to control for:
- A **confounder** (Z → X and Z → Y): control for it.
- A **mediator** (X → M → Y): don't control for it if you want X's total effect; it's part of how X works.
- A **collider** (X → C ← Y): **never** control for it. Selecting or splitting on a common effect creates a correlation between its causes. Berkson's paradox in the lesson is exactly this: admission is a collider of test score and grades.

Judea Pearl's *The Book of Why* explains these ideas without equations.

### Natural experiments and other methods

When you can't randomise, you can sometimes find situations where chance did the assigning: a lottery for school places, a policy that applied only to people born after a certain date, a border between two regions. Methods such as **difference-in-differences**, **regression discontinuity**, **instrumental variables** and **matching** try to mimic an experiment with observational data. Each relies on assumptions that must be argued, not just computed.

### Why the confounder slider gives r = strength²

In the playground, X = s·Z + √(1 − s²)·noise and Y = s·Z + √(1 − s²)·other noise, with Z and the noises independent with SD 1. Then X and Y each have SD 1, and their covariance is s² (only the shared Z part contributes), so their correlation is s².

### Partial correlation in one formula

For three variables, the partial correlation of x and y controlling for z is

$$r_{xy \cdot z} = \frac{r_{xy} - r_{xz}\, r_{yz}}{\sqrt{1 - r_{xz}^2}\,\sqrt{1 - r_{yz}^2}}$$

which gives the same answer as correlating the leftovers (residuals) after regressing each on z (exercise 3).

</details>

## Summary

- **Correlation is not causation.** Before believing "X causes Y", rule out a **confounder**, **reverse causation**, **shared trends or chance**, and **selection**.
- **Controlling for a confounder** (comparing within groups, partial correlation, standardisation) removes its effect, but only for confounders you measured.
- **Simpson's paradox:** a trend can reverse within every group. Which comparison is fair depends on the causal story: split by confounders, not by mediators or colliders.
- **Randomised experiments** break confounding, because a coin flip is unrelated to everything else. That's why they're the gold standard (A/B tests, [Lesson 28](../28-ab-testing-case-study/)).
- **For prediction, correlation is enough; for decisions about interventions, you need causation.**

## Further reading

- P. J. Bickel, E. A. Hammel and J. W. O'Connell (1975), "Sex Bias in Graduate Admissions: Data from Berkeley", *Science* 187(4175): 398–404.
- C. R. Charig, D. R. Webb, S. R. Payne and J. E. A. Wickham (1986), "Comparison of treatment of renal calculi by open surgery, percutaneous nephrolithotomy, and extracorporeal shockwave lithotripsy", *British Medical Journal* 292: 879–882. The kidney-stone data.
- J. Pearl and D. Mackenzie (2018), *The Book of Why: The New Science of Cause and Effect*, Basic Books. Causal diagrams for everyone.
- R. Caruana and others (2015), "Intelligible Models for HealthCare: Predicting Pneumonia Risk and Hospital 30-day Readmission", *KDD 2015*. The asthma example.
- T. Vigen, [*Spurious Correlations*](https://www.tylervigen.com/spurious-correlations). Coincidences in real data.

## Navigation

← Previous: [M01-07 Covariance and correlation](../07-covariance-correlation/) · Next: [M01-09 Probability basics](../09-probability-basics-sets-counting/) →
