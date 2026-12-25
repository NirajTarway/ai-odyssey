# Types of data and measurement scales

*M01 Statistics & Probability · Part 1: Math · Lesson 1 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/01-types-of-data/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/01-types-of-data/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/01-types-of-data/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/01-types-of-data/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell numerical data from categorical data<br>• tell discrete from continuous, and nominal from ordinal<br>• place a variable on the nominal / ordinal / interval / ratio scale<br>• choose the summaries and the chart that suit each type<br>• store types correctly in pandas (ordered categories, codes as text) |
| **Before you start** | Python basics, [pandas](../../../00-foundations/00-python/05-pandas-essentials/) and [plotting](../../../00-foundations/00-python/06-plotting/) from Part 0. No statistics needed: this is the first lesson of the module |
| **Time** | about 60–75 minutes (lesson 30, playground 15, exercises 30) |
| **Compute** | any laptop or free Google Colab, no GPU. The penguins data downloads in a second; the notebooks fall back to a simulated copy if you're offline |

## The picture

![Sunburst diagram: all data splits into categorical (nominal and ordinal) and numerical (discrete and continuous), each with examples such as island, star rating, number of children and bill length.](images/four-kinds-of-data.png)

*Every column belongs to one of four kinds, and the kind decides which averages, charts and models make sense.*

## Why it matters

Look at this table of penguins:

| species | island | bill_length_mm | body_mass_g | sex |
|---|---|---|---|---|
| Adelie | Torgersen | 39.1 | 3750 | Male |
| Gentoo | Biscoe | 46.1 | 4500 | Female |

"What's the average body mass?" is a sensible question. "What's the average island?" is nonsense. Yet to a computer, both columns are just values in a table, and pandas will happily average a column of **country codes** and give you 425.9.

Every analysis starts with the question **"what kind of data is this?"** The answer decides:
- which **summaries** make sense (mean? median? only counts?)
- which **chart** to draw (histogram? bar chart?)
- how to **clean** and store the column
- later, how a **machine learning model** has to receive it, and whether a prediction task is *regression* (predict a number) or *classification* (predict a category)

## Intuition: two families, four kinds

```
                         All data
               ┌────────────┴────────────┐
          Numerical                  Categorical
       (how much? how many?)        (which group?)
        ┌──────┴──────┐            ┌──────┴──────┐
    Discrete     Continuous     Nominal       Ordinal
    (counted)    (measured)    (no order)   (natural order)
   people at a   body mass,    species,     T-shirt size,
   table, goals  time, a bill  island       star rating
```

Two quick tests:
- **Discrete or continuous?** Could a value *between* two possible values exist? 2.5 people: no (discrete). 4,012.7 g: yes (continuous).
- **Nominal or ordinal?** Can you sort the labels from low to high in a way everyone agrees on? S < M < L: yes (ordinal). Adelie, Chinstrap, Gentoo: no (nominal).

> **The computer sees storage, you know meaning.** Penguin body mass is stored as whole numbers (the scales rounded to 25 g), but it's a measurement, so it's continuous. A country code is stored as a number, but it's a label, so it's categorical.

## Definitions: the four scales of measurement

A second classification, from the psychologist S. S. Stevens (1946), describes what you can **do** with the values. Remember it as **NOIR**:

| Scale | Allowed operations | Example | Summaries it unlocks |
|---|---|---|---|
| **Nominal** | = ≠ | species, blood type, ZIP code | counts, proportions, mode |
| **Ordinal** | = ≠ < > | star rating, T-shirt size, medal | + median, percentiles, min, max |
| **Interval** | = ≠ < > + − | temperature in °C, calendar year | + mean, standard deviation, differences |
| **Ratio** | = ≠ < > + − × ÷ | mass, length, money, counts, durations | + ratios ("twice as much"), coefficient of variation |

Each scale allows everything above it, plus one more operation.

**Interval vs ratio: it's all about zero.** On a ratio scale, zero means *none of it*: 0 g is no mass, so 4,000 g really is twice 2,000 g. On an interval scale, zero is an arbitrary point: 0 °C is just where water freezes. Is 20 °C twice as hot as 10 °C? In Fahrenheit the same two days are 50 °F and 68 °F (a ratio of 1.36), and in Kelvin 283.15 K and 293.15 K (1.04). A real fact can't depend on the units, so the "twice" is meaningless. Differences, though, work: "10 degrees warmer" is true in every unit.

### Matching charts

| Kind | Chart | Why |
|---|---|---|
| Nominal | bar chart, bars sorted by count | the labels have no order of their own |
| Ordinal | bar chart in the **natural order** | the order is information: never re-sort it |
| Discrete | one bar per value, with gaps | values in between can't happen |
| Continuous | histogram (or box plot) | groups nearby values into bins |

### In pandas

| Meaning | Store it as | Example |
|---|---|---|
| nominal | `"category"` (or text) | `df["island"].astype("category")` |
| ordinal | **ordered** categorical | `pd.Categorical(df["day"], categories=["Thur", "Fri", "Sat", "Sun"], ordered=True)` |
| codes, IDs, ZIP codes | text | `pd.read_csv(..., dtype={"zip": str})` |
| yes / no | `bool` | `df["gift_wrap"].map({"yes": True, "no": False})` |
| numbers | `int64` / `float64` | (pandas uses `float64` when values are missing) |

<details>
<summary><strong>Optional deep dive: where the categories get fuzzy</strong></summary>

### Are ratings ordinal or interval?

A 1–5 star rating, or a survey answer from "strongly disagree" to "strongly agree" (a **Likert item**), is strictly ordinal: nobody has shown that the step from 1 to 2 equals the step from 4 to 5. In practice, people average such ratings all the time, and with many items and many respondents this often works reasonably well. The safe habit: **always also show the distribution** (how many 1s, 2s, ... 5s), because very different distributions can share the same mean. The lesson shows two products that both "average 3 stars".

### Stevens' scales are a guide, not a law

Statisticians have criticised the NOIR scheme for being too rigid (see Velleman and Wilkinson, 1993, below). The same variable can sit on different scales depending on the question: income is a ratio variable, but if you only care whether someone is "above the poverty line" it becomes a binary category. Use the scales to **ask the right questions** before you calculate, not as a rule that forbids anything.

### Special kinds you'll meet later

- **Binary** (dichotomous) data: exactly two categories (smoker yes/no). Often stored as 0/1, which makes the mean equal to the **proportion** of 1s.
- **Circular** data: compass directions, time of day, day of the year. They have an order, but no start or end (after 23:59 comes 00:00), so ordinary means fail: the average of 350° and 10° is 0°, not 180°. They need special *circular* statistics.
- **Dates and times**: interval scale for points in time (the date), ratio scale for durations (how long it took). pandas has its own `datetime64` and `timedelta64` types ([M04-06](../../../02-data-science/04-data-wrangling/06-types-duplicates-strings-dates/)).
- **Unstructured data**: free text, images, audio. These don't fit in one column at all. Turning them into numbers is a big part of machine learning ([M06-03](../../../02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/), and the deep learning modules).

### Binning loses information

Cutting a continuous column into groups (`pd.cut`) turns it into an ordinal one. It can make results easier to explain, but every value in a group is then treated the same. With penguin body mass cut into 3 equal-width groups, replacing each penguin by the middle of its group is off by about 285 g on average (36% of the standard deviation). The interactive notebook lets you try other numbers of groups.

</details>

## Summary

- **Numerical** data answers "how much / how many?". **Categorical** data answers "which group?".
- Numbers are **discrete** (counted) or **continuous** (measured). Categories are **nominal** (no order) or **ordinal** (natural order).
- **NOIR:** nominal (=), ordinal (+ order), interval (+ differences), ratio (+ ratios, because zero means "none"). Each step unlocks more summaries.
- **Check every column yourself:** codes stored as numbers are labels, rounded measurements are still continuous, ordinal text needs an explicit order, and `read_csv` can silently drop leading zeros.
- **The type decides** the summary, the chart, the cleaning, and later the machine learning encoding and the kind of prediction.

## Further reading

- S. S. Stevens (1946), "On the Theory of Scales of Measurement", *Science* 103(2684): 677–680. The original four scales, in four pages.
- P. F. Velleman and L. Wilkinson (1993), "Nominal, Ordinal, Interval, and Ratio Typologies Are Misleading", *The American Statistician* 47(1): 65–72. A thoughtful critique.
- D. Diez, M. Çetinkaya-Rundel and C. Barr, [*OpenIntro Statistics*](https://www.openintro.org/book/os/) (free textbook), Chapter 1: "Introduction to data".
- pandas user guide: [Categorical data](https://pandas.pydata.org/docs/user_guide/categorical.html)
- [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/): the story and source of the penguins dataset (Gorman, Williams and Fraser, 2014)

## Navigation

← Previous: [M00 Python for Data Science](../../../00-foundations/00-python/) · Next: [M01-02 Mean, median, mode](../02-mean-median-mode/) →
