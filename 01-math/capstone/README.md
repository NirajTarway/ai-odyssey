# Capstone: Statistical analysis report

*Part 1: Math · Capstone project*

| Notebook | Open |
|---|---|
| Starter (scaffolding with TODOs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/capstone/starter.ipynb) |
| Reference solution (one complete worked answer) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/capstone/reference_solution.ipynb) |

## The brief

Pick a question of the form **"Does X affect Y?"** and answer it with data: descriptive statistics, visualisations, a suitable hypothesis test and confidence intervals. Then write a **1-2 page report** that a non-statistician (a head teacher, a manager, a parent) could understand and act on.

This isn't a normal lesson: **you make the decisions**. The starter notebook gives you a data loader, five milestones with checkpoints, and a report template, but no step-by-step code. The reference solution shows one good answer; open it only after you've tried.

| | |
|---|---|
| **Skills** | everything from [M01 Statistics & Probability](../01-statistics/), plus least squares from [M02-06](../02-linear-algebra/06-linear-systems-least-squares/) for adjusting for confounders |
| **Time** | about 6-10 hours, over several sessions |
| **Compute** | any laptop or free Google Colab; the suggested data is about 40 KB |
| **Deliverables** | your completed notebook, with the report as its final section (or as a separate 1-2 page document) |

## Goals

By the end you will have:

1. turned a vague question into a precise, testable one, and **fixed your main analysis before looking at the results**
2. checked the data's quality and made (and justified) decisions about odd values
3. described and visualised the outcome by group
4. chosen and run a suitable test, and reported an **effect size with a 95% confidence interval**, not just a p-value
5. checked the result with a resampling method, looked for **confounders**, and tested how sensitive the answer is to your decisions
6. written a short, honest report: numbers with uncertainty, limitations, and a conclusion that doesn't overclaim cause and effect

## Milestones

| # | Milestone | You'll use | Checkpoint |
|---|---|---|---|
| 1 | **The question and the data**: choose X and Y; plan the main test and the size of difference that would matter | [Types of data](../01-statistics/01-types-of-data/), [multiple comparisons](../01-statistics/26-multiple-comparisons/) | you can name X, Y, their types, the sample size and your planned test |
| 2 | **Describe and visualise**: data-quality checks, summary table by group, at least two interactive charts | [mean/median/mode](../01-statistics/02-mean-median-mode/), [spread](../01-statistics/03-spread-variance-std-iqr/), [box plots](../01-statistics/06-percentiles-box-plots-z-scores/) | you can guess the answer from the table and charts |
| 3 | **Test and estimate**: the main test with its assumptions, an effect size and 95% CI, a bootstrap or permutation check | [hypothesis tests](../01-statistics/23-hypothesis-testing-fundamentals/), [t-tests, chi-square, ANOVA](../01-statistics/24-t-tests-chi-square-anova/), [non-parametric tests](../01-statistics/25-non-parametric-tests/), [confidence intervals](../01-statistics/22-confidence-intervals/), [resampling](../01-statistics/27-bootstrapping-permutation-tests/) | "X is associated with a difference of ___ (95% CI ___ to ___) in Y; p = ___" |
| 4 | **Could something else explain it?**: confounders, an adjusted comparison, a sensitivity analysis | [correlation vs causation](../01-statistics/08-correlation-vs-causation/), [least squares](../02-linear-algebra/06-linear-systems-least-squares/) | you can say how robust the answer is, and what would prove causation |
| 5 | **The report**: 1-2 pages from the template, then self-assessment with the rubric below | [A/B testing case study](../01-statistics/28-ab-testing-case-study/) (a model of clear reporting) | a reader with no statistics can state your conclusion and its uncertainty |

## Datasets

**Suggested: UCI Student Performance** (Cortez and Silva, 2008; [UCI page](https://archive.ics.uci.edu/dataset/320/student+performance); licence CC BY 4.0). 395 maths and 649 Portuguese students from two Portuguese secondary schools, with 30 background variables (study time, past failures, absences, family, internet, plans for higher education...) and three grades on a 0-20 scale. The starter's `load_students()` downloads it; without internet it builds a clearly labelled simulated stand-in for practice. Questions to try: study time, internet at home, extra paid classes, wanting higher education, or absences vs the final grade.

**Alternatives** (2-3 to choose from if you prefer another topic):

- **World Happiness Report** ([worldhappiness.report](https://worldhappiness.report/), free data downloads with each year's report): country happiness scores with GDP per person, social support, life expectancy, freedom, generosity and corruption. Example: "Do countries with more social support report higher life satisfaction, once GDP is taken into account?"
- **A public A/B test dataset**: for example the "Cookie Cats" mobile-game experiment (gate at level 30 vs level 40, 90,189 players, 1- and 7-day retention), available on Kaggle with a free account. Because the groups were randomised, this one *can* support a causal conclusion: compare the reasoning with M01-28.
- **No download needed**: Plotly's bundled `px.data.tips()` (does the day, time or smoking affect the tip percentage?) or `px.data.gapminder()` (did life expectancy rise more in some continents than others between 1952 and 2007?).

## Self-assessment rubric

Score each row from 1 to 4; 15 or more out of 20 is a strong report.

| Criterion | 1: beginning | 2: developing | 3: proficient | 4: excellent |
|---|---|---|---|---|
| **Question and plan** | vague question; no planned test | clear question, test chosen after seeing results | clear question; main test planned in advance | as 3, plus a stated difference that would matter in practice |
| **Data handling** | no quality checks | checks done, problems ignored | problems found and handled | as 3, with the decision justified and a sensitivity analysis |
| **Analysis** | a p-value only | suitable test, no effect size or interval | suitable test with assumptions, effect size and 95% CI | as 3, plus a resampling check and an adjustment for confounders |
| **Visuals** | none, or unreadable | charts without labels or units | clear, labelled charts of the distribution by group | as 3, interactive, with uncertainty shown (intervals) |
| **Communication** | jargon, no numbers | numbers without uncertainty | numbers with units and intervals; limitations stated | as 3, plus a conclusion a non-statistician can act on, without claiming more than the data shows |

## Tips

- **Decide before you look.** Write your main test down first. If you try ten comparisons, one will look significant by chance (M01-26).
- **"Significant" isn't "important".** Always say how big the difference is, with its interval.
- **Association isn't causation.** Unless X was randomised, name the confounders you checked and those you couldn't.
- **Show the data, not just the means.** Box or strip plots reveal overlaps and odd values that a table hides.
- **Write for a busy reader.** Lead with the answer; put the method second.

## What the reference solution found

The [reference solution](reference_solution.ipynb) asks *"Do students who study more get better maths grades?"*. It finds that 38 final grades of 0 are students who missed the exam, compares students who study at least 5 hours a week (n = 83) with the rest (n = 274), and finds **+1.4 points out of 20 (95% CI 0.6 to 2.2; Welch p = 0.0006)**, the same after adjusting for past failures and sex, and 1.2 points (95% CI 0.1 to 2.3) with the missing-exam students included. Its report concludes that regular study is associated with modestly higher grades, while only an experiment could establish how much of that is causal. Your answer may differ and still be excellent.

## Navigation

← Back to [Part 1: Math](../) · Last lesson: [M03-09 Jacobian, Hessian and Taylor approximations](../03-calculus/09-jacobian-hessian-taylor/) · Next part: [Part 2: Data Science](../../02-data-science/) →
