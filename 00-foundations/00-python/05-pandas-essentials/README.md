# pandas essentials

*M00 Python for Data Science · Part 0: Foundations · Lesson 5 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/05-pandas-essentials/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/05-pandas-essentials/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/05-pandas-essentials/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/00-foundations/00-python/05-pandas-essentials/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • build **Series** and **DataFrames**, and read and write CSV files<br>• take a first look with `head`, `info` and `describe`<br>• select with `[]`, **`loc`** and **`iloc`**, filter rows, sort and add columns<br>• count with `value_counts` and summarise groups with **`groupby`**<br>• combine tables with **`merge`** and handle **missing values** |
| **Before you start** | [M00-04 NumPy essentials](../04-numpy-essentials/) |
| **Time** | about 90 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the restaurant **tips** (244 meals; from seaborn's data repository, with Plotly's bundled copy as a fallback) and the **Palmer Penguins** (344 birds; Gorman, Williams and Fraser, 2014; CC0) |

## The picture

![Bar chart of the average tip percentage by day: Thursday 16.1, Friday 17.0, Saturday 15.3, Sunday 16.7.](images/average-tip-by-day.png)

*A question ("which day tips best?") answered with one `groupby`. Look at the axis: the days hardly differ.*

## Why it matters

Most data arrives as a table: rows of records, columns of measurements, mixing numbers and text. pandas is Python's table tool. It reads a file in one line and lets you select, filter, sort and summarise by column name instead of position. Nearly every later lesson loads its data with pandas, and scikit-learn accepts DataFrames directly.

## Intuition

A DataFrame is a spreadsheet with a programming language attached. Each column is a NumPy array with a name; the **index** is a column of row labels on the left. `groupby` is the pivot-table idea: **split** the rows into groups, **apply** a summary to each, **combine** the results into a new table. `merge` is a lookup that copies columns from one table into another wherever a key matches.

## Definitions

| Term | Meaning | Example |
|---|---|---|
| Series | one labelled column | `tips["tip"]` |
| DataFrame | a table of named columns sharing one index | `tips` |
| index, label | the row labels; one row's label | `0, 1, ..., 243` |
| `loc` / `iloc` | select by **label** / by **position** | `tips.loc[172]`, `tips.iloc[0]` |
| boolean filter | keep the rows where a condition is True | `tips[tips["size"] >= 5]` |
| `groupby` | split rows into groups, summarise each | `tips.groupby("day")["tip"].mean()` |
| `merge` | join two tables on a shared key column | `tips.merge(day_info, on="day", how="left")` |
| `NaN` | a missing value ("not a number") | penguins with no recorded sex |

## Results from the lesson

| Question | Answer |
|---|---|
| shape of the tips table | **(244, 7)**: 244 meals × 7 columns |
| parties of 5 or more; Sunday dinners; weekend meals | **9**; **76**; **163** |
| the most generous tip | **71% of the bill** (label 172: a $5.15 tip on $7.25) |
| busiest day | **Saturday, 87 meals** (36%); Friday has only 19 |
| average tip percentage by day | Fri 17.0%, Sun 16.7%, Thur 16.1%, Sat 15.3% |
| lunch vs dinner | **68 lunches, 176 dinners**; lunches are almost all on Thursday, and weekends are dinner-only |
| a left merge with a weekday-only table | **163 meals get `NaN`** (the weekend ones); an inner merge keeps **81** |
| missing penguin data | **2 birds with no measurements, 11 with no sex**; `dropna()` leaves **333** of 344 |
| males vs females | males are heavier in every species: by about 670 g (Adelie), 410 g (Chinstrap) and 800 g (Gentoo) |

## The playground

| Section | What you do |
|---|---|
| Groupby explorer | choose a table, one or two grouping columns, a value and a statistic; see the pandas code, the table and a chart |
| Filter builder | filter meals with sliders and checkboxes and read the generated filter code |
| Drill down | click through day → time → smoker in a sunburst (works without a kernel) |
| `loc` vs `iloc` | sort the table and see when labels and positions disagree |
| Penguin groups | compare species and sexes on any measurement (works without a kernel) |

<details>
<summary><b>Deep dive: views, copies and <code>SettingWithCopyWarning</code></b></summary>

Selecting rows can give you either a **view** of the original data or a **copy**, and older pandas didn't always tell you which. So code like

```python
sunday = tips[tips["day"] == "Sun"]
sunday["tip"] = 0        # changes sunday, or tips, or neither?
```

raised the famous `SettingWithCopyWarning`. pandas 3 switched to **copy-on-write**: every selection behaves like a copy, and the original never changes unless you assign to it directly with `tips.loc[mask, "tip"] = 0`. Two habits keep your code correct in every version: change a table with a single `loc[rows, columns] = value`, and write `.copy()` when you want an independent subset to edit.

Text columns differ between versions too: pandas 2 shows them as `object`, and pandas 3 as `str`. Code from this course works the same in both.

</details>

## Summary

- A DataFrame is a table of named columns (Series) sharing an index of row labels.
- `read_csv` loads a file; `head`, `info` and `describe` give a first look.
- `loc` selects by label, `iloc` by position; after sorting or filtering they disagree.
- Filters are boolean masks combined with `&`, the pipe (or) and `~`, with brackets around each condition.
- `groupby(...).agg(...)` summarises groups; check the counts before trusting an average.
- `merge(..., how="left")` adds columns from a lookup table; unmatched rows get `NaN`.
- `isna().sum()` counts missing values; `dropna(subset=...)` drops only what a question needs.

## Further reading

- [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html) and the [pandas user guide](https://pandas.pydata.org/docs/user_guide/index.html).
- [Group by: split-apply-combine](https://pandas.pydata.org/docs/user_guide/groupby.html) and [merge, join and concatenate](https://pandas.pydata.org/docs/user_guide/merging.html).
- Wes McKinney, [*Python for Data Analysis*, 3rd edition](https://wesmckinney.com/book/), free online.
- Data: [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) (Horst, Hill and Gorman); the [tips data](https://github.com/mwaskom/seaborn-data) (Bryant and Smith, 1995).

## Navigation

← Previous: [M00-04 NumPy essentials](../04-numpy-essentials/) · ↑ [M00 Python for Data Science](../) · Next: [M00-06 Plotting with Matplotlib, Seaborn and Plotly](../06-plotting/) →
