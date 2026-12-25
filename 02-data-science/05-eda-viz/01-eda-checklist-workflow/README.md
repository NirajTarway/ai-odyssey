# An EDA checklist and workflow

*M05 EDA & Visualization · Part 2: Data Science · Lesson 1 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/01-eda-checklist-workflow/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/01-eda-checklist-workflow/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/01-eda-checklist-workflow/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/01-eda-checklist-workflow/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • work through a **nine-step EDA checklist**: context, shape and types, duplicates and redundancy, missing values, distributions, target, relationships, anomalies, questions<br>• find what a quick look misses: duplicates that are real people, a column that **leaks** the answer, a **confounder**, anomalies with a story<br>• turn findings into written questions and decisions<br>• use an automated profile, and know its limits |
| **Before you start** | [M04 Data Wrangling](../../04-data-wrangling/), especially [missing values](../../04-data-wrangling/04-handling-missing-values/) and [outliers](../../04-data-wrangling/05-detecting-handling-outliers/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the Titanic passenger list (891 passengers; seaborn's copy of the [Kaggle training set](https://www.kaggle.com/c/titanic)) and [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) (344 penguins). Without internet, simulated stand-ins replace both, and the notebooks say so. The optional profiling report needs `ydata-profiling`, which isn't installed by default. |

## The picture

![Heatmap of Titanic survival rates: 97%, 92% and 50% for women in first, second and third class, and 37%, 16% and 14% for men.](images/survival-by-class-and-sex.png)

*Six numbers from a first look at the data, and most of the story is already there.*

## Why it matters

Exploratory data analysis is the first look at data, before any model or report. In the Titanic data it finds 107 "duplicate" rows that are really different passengers, a column (`alive`) that is the target in disguise, and a port whose higher survival is mostly about class. None of these shows up in a summary table or an automated report; all of them would mislead a model or a conclusion.

## Intuition

Ask the data the same nine questions every time, and **write down** what you find. Mechanical steps (counts, types, missing values) can be automated. The valuable ones can't: knowing what a row is, which column is the outcome, why a value is odd, and what else differs between two groups.

## The checklist

| # | Step | The question |
|---|---|---|
| 1 | Context | What is one row? Where does the data come from? What's the target? |
| 2 | Shape and types | How big is it? Is every column the right type? |
| 3 | Duplicates and redundancy | Are rows repeated? Do columns repeat each other? |
| 4 | Missing values | What's missing, how much, and is there a pattern? |
| 5 | Distributions | What does each column look like on its own? |
| 6 | The target | How is the outcome distributed? |
| 7 | Relationships | How do features relate to the target and to each other? |
| 8 | Anomalies | What's surprising, impossible or extreme? |
| 9 | Questions | What did we learn, what's unclear, what next? |

## Results from the lesson

| Question | Answer |
|---|---|
| duplicates | **107** identical rows, but mostly third-class passengers with no recorded age: different people, not duplicates |
| redundancy and leakage | `pclass`/`class`, `embarked`/`embark_town`, `who` → `adult_male`; **`alive` = `survived`** |
| missing | deck 77%, age 20%, port 2 passengers |
| target | **38.4%** survived |
| relationships | women in first class 97%, men in third class 14%; Cherbourg 55% vs Southampton 34%, largely because half of Cherbourg's passengers were first class |
| anomalies | 15 zero fares (all men from Southampton travelling alone); 3 fares of 512.33 pounds on one shared ticket |

## The playground

| Section | What you do |
|---|---|
| Column overview | missing values, distinct values and skewness for every column (works without a kernel) |
| Column explorer | any column's distribution and survival rate against the 38% baseline |
| Survival by two variables | a heatmap for eight pairs of variables, with passenger counts (works without a kernel) |
| Passenger flows | drag the axes of a parallel-categories chart from class to outcome (works without a kernel) |
| Profile thresholds | change the rules of an automated profile and see what gets flagged |

<details>
<summary><b>Deep dive: why automated profiles can't find leakage</b></summary>

A profiling tool sees each column as numbers or labels. It can notice that `alive` and `survived` are perfectly associated, but it can't know that one of them is the **outcome** you want to predict, or that the other was recorded **after** the outcome happened. That's what makes a feature leak: it contains information that wouldn't be available at the moment of prediction. The same goes for subtler cases: a "date of last contact" that's only filled in for customers who churned, or a "treatment" column in medical data that's decided after the diagnosis. Catching them needs a question no tool asks: **when, and how, was each column recorded?**

</details>

## Summary

- Run the nine steps every time, and write the findings down as questions and decisions.
- A duplicate row is only a duplicate record if the columns identify what a row describes.
- Look for columns that restate the target (leakage) and for other variables that differ between groups (confounding).
- Read the actual rows behind every surprising number.
- Automated profiles speed up counting; judgement does the rest.

## Further reading

- John W. Tukey, *Exploratory Data Analysis* (1977), the book that named the field.
- Roger D. Peng and Elizabeth Matsui, [*The Art of Data Science*](https://leanpub.com/artofdatascience) (2015): the epicycles of asking and refining questions.
- [ydata-profiling documentation](https://docs.profiling.ydata.ai/), for when you want the full automated report.

## Navigation

← Previous: [M04-08 Tidy data and reshaping](../../04-data-wrangling/08-tidy-data-reshaping/) · ↑ [M05 EDA & Visualization](../) · Next: [M05-02 Univariate analysis](../02-univariate-analysis/) →
