# Tidy data and reshaping

*M04 Data Wrangling & SQL · Part 2: Data Science · Lesson 8 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/08-tidy-data-reshaping/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/08-tidy-data-reshaping/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/08-tidy-data-reshaping/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/08-tidy-data-reshaping/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • recognise **tidy** data, and the five common ways tables break the rules<br>• reshape wide → long with **`melt`** and long → wide with **`pivot`**<br>• untangle headers that hold two things (`lifeExp_1952`)<br>• summarise with **`pivot_table`**, and know why `pivot` refuses duplicates<br>• move between index and columns with **`stack`** / **`unstack`**<br>• pick the right shape for analysis, charts, people and models |
| **Before you start** | [M04-06 Types, duplicates, strings and dates](../06-types-duplicates-strings-dates/) and [M00-05 pandas](../../../00-foundations/00-python/05-pandas-essentials/) |
| **Time** | about 75 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Gapminder](https://www.gapminder.org/data/) (142 countries, 1952 to 2007 every five years: life expectancy, population, GDP per person), bundled with Plotly, so no download is needed. The lesson reshapes it into the awkward layouts real downloads come in. |

## The picture

![Heatmap of life expectancy by continent and year from 1952 to 2007: Africa rises from 38.8 to 54.6, Oceania from 69.2 to 81.1.](images/wide-table.png)

*The same numbers can be stored long (one row per value) or wide (one column per year). This wide table is ready to be drawn.*

## Why it matters

Statistics offices and spreadsheets publish **wide** tables: one column per year, readable at a glance. pandas, Plotly and seaborn want **tidy** ones: one column per variable. The animated Gapminder chart is one `px.scatter` call on a tidy table, and a loop of hand-built frames on a wide one. Reshaping is the bridge, and it's a few lines once you know the moves.

## Intuition

**Tidy** (Wickham, 2014): each **variable** is a column, each **observation** is a row, each **value** is a cell. In Gapminder an observation is a country in a year. A table with one column per year hides a variable (year) in its headers: `melt` brings it out. A table with a `measure` column holding "lifeExp", "pop", ... has variables in its rows: `pivot` puts them back into columns. Reshaping only moves values around; it never creates or loses any.

## The moves

| Move | Direction | Use it when |
|---|---|---|
| `melt(id_vars=...)` | wide → long | values are hiding in the column headers |
| `pivot(index, columns, values)` | long → wide | each (row, column) pair has exactly one value |
| `pivot_table(..., aggfunc=)` | long → summary table | several values per cell: summarise them |
| `str.split` / `str.extract` | one header → two columns | headers like `lifeExp_1952` |
| `stack` / `unstack` | columns ↔ index | after a `groupby` on two keys |
| `pd.concat` | many tables → one | one file per year, region or product |

## Results from the lesson

| Question | Answer |
|---|---|
| wide life-expectancy table | 142 rows × 12 years → `melt` → **1,704** rows (the year column needs `astype(int)`) |
| `pivot` by continent | refuses: up to 52 countries per (continent, year) cell; `pivot_table` averages them |
| mean life expectancy (unweighted) | Africa 39 → 55 years, Europe 64 → 78 (1952 → 2007) |
| 36 combined headers | melt, split, pivot → back to 1,704 tidy rows |
| population by continent | Asia 1.4 → 3.8 billion; Africa 238 → 930 million |
| population-weighted life expectancy | Asia 43 → 69 years, the steepest rise |

## The playground

| Section | What you do |
|---|---|
| Watch a reshape | step through wide → long → wide with each year colour-coded (works without a kernel) |
| Messy-table gallery | four messy layouts, the code that tidies each, and a check against the original |
| Pivot builder | rows, columns, variable and summary: `pivot` or `pivot_table`, with a heatmap |
| Tidy data in motion | the animated bubble chart from one call on a tidy table (works without a kernel) |
| Wide data as a heatmap | life expectancy by country and year, per continent (works without a kernel) |

<details>
<summary><b>Deep dive: tidy is about meaning, not shape</b></summary>

Whether a table is tidy depends on what you count as a variable and an observation, which depends on the question. For comparing countries, "life expectancy in 1952" and "life expectancy in 2007" can be treated as two variables of one observation (a country): then the wide table *is* the right one, and it's exactly what a model with one row per country needs. For tracking change over time, the year is a variable and the long table is tidy.

Two practical tests help. If you want to `groupby`, filter or plot by something that sits in the headers, it should be a column: melt. If one column holds values with different units (years and people and dollars in one `value` column), those are different variables: pivot them apart.

</details>

## Summary

- Tidy: each variable a column, each observation a row, each value a cell.
- `melt` (wide → long), `pivot` (long → wide, unique cells), `pivot_table` (with aggregation).
- Split combined headers with `str.split` or an anchored regex; check the new column's type.
- `stack` / `unstack` move index levels to and from the columns.
- Tidy for pandas and Plotly; wide for people, heatmaps and model features.

## Further reading

- Hadley Wickham, ["Tidy Data"](https://www.jstatsoft.org/article/view/v059i10), *Journal of Statistical Software* 59(10), 2014.
- pandas user guide: [Reshaping and pivot tables](https://pandas.pydata.org/docs/user_guide/reshaping.html).
- Hans Rosling's [Gapminder](https://www.gapminder.org/) and its tools for exploring the same data.

## Navigation

← Previous: [M04-07 Scaling, normalization and transforms](../07-scaling-normalization-transforms/) · ↑ [M04 Data Wrangling & SQL](../) · Next module: [M05-01 An EDA checklist and workflow](../../05-eda-viz/01-eda-checklist-workflow/) →
