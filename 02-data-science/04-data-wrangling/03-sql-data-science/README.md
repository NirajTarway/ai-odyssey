# SQL for data science

*M04 Data Wrangling & SQL · Part 2: Data Science · Lesson 3 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/03-sql-data-science/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/03-sql-data-science/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/03-sql-data-science/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/04-data-wrangling/03-sql-data-science/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read a database's tables, keys and relations<br>• write `SELECT`, `WHERE`, `ORDER BY`, `LIMIT`, aggregates, `GROUP BY` and `HAVING`<br>• combine tables with inner, left, right and full joins, and anti-joins<br>• use subqueries, `WITH` (CTEs) and window functions (`OVER`)<br>• translate every query into pandas, and run SQL on DataFrames and files with DuckDB |
| **Before you start** | [M04-02 Getting data](../02-getting-data-files-apis-scraping/) and [M00-05 pandas](../../../00-foundations/00-python/05-pandas-essentials/) |
| **Time** | about 90 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Chinook](https://github.com/lerocha/chinook-database) (MIT licence, © Luis Rocha), a sample SQLite database of a digital music shop: 275 artists, 3,503 tracks, 59 customers, 412 invoices (2021-2025). The customers and sales are fictional and generated. The notebooks download it once (about 1 MB); without internet they build a small simulated database with the same main tables, and say so. |

## The picture

![Venn diagram of an SQL join: 24 countries with sales, 8 with targets, and 5 in both, which are listed in the resulting table.](images/inner-join.png)

*Which rows survive a join? An `INNER JOIN` keeps the 5 countries that appear in both tables; 19 + 3 disappear silently.*

## Why it matters

Most organisations keep their data in databases, and SQL is how you ask them questions. It's one of the most requested skills in data job adverts, it works the same way in SQLite, PostgreSQL, BigQuery or Snowflake, and its core ideas (filter, group, join) are exactly the ones you use in pandas. Sending a query to the database and bringing back only the answer is also how you work with data too big for your computer.

## Intuition

A database is a set of linked spreadsheets. Each fact is stored once (an artist's name lives in one row of `Artist`), and tables point at each other with **keys** (`Album.ArtistId`). A query is a recipe in one sentence: *from* these tables, *where* this is true, *grouped by* that, give me *these columns*, *ordered* like so. You describe **what** you want; the database decides **how** to get it.

## The order a query runs in

| Step | Clause | Consequence |
|---|---|---|
| 1 | `FROM`, `JOIN` | tables are combined first |
| 2 | `WHERE` | row filter: no aggregates here |
| 3 | `GROUP BY` | groups are formed |
| 4 | `HAVING` | group filter: aggregates allowed |
| 5 | `SELECT` | columns, aliases and window functions are computed |
| 6 | `ORDER BY` | can use aliases from `SELECT` |
| 7 | `LIMIT` | keeps the first rows |

## SQL and pandas side by side

| SQL | pandas |
|---|---|
| `SELECT a, b FROM t WHERE x > 5` | `t.loc[t["x"] > 5, ["a", "b"]]` |
| `ORDER BY x DESC LIMIT 5` | `.sort_values("x", ascending=False).head(5)` |
| `GROUP BY g` with `COUNT`, `SUM`, `AVG` | `.groupby("g").agg(n=("x", "size"), total=("x", "sum"), mean=("x", "mean"))` |
| `HAVING COUNT(*) >= 5` | filter after the `groupby` |
| `JOIN` / `LEFT JOIN` / `FULL OUTER JOIN` | `merge(how="inner" / "left" / "outer")` |
| anti-join: `LEFT JOIN ... WHERE right.key IS NULL` | `merge(how="left", indicator=True)`, keep `"left_only"` |
| `SUM(x) OVER (ORDER BY t)` | `.cumsum()` |
| `LAG(x) OVER (PARTITION BY g ORDER BY t)` | `.groupby("g")["x"].shift()` |
| `RANK() OVER (PARTITION BY g ORDER BY x DESC)` | `.groupby("g")["x"].rank(method="min", ascending=False)` |

## Results from the lesson

| Question | Answer (full Chinook database) |
|---|---|
| biggest markets | USA **523.06** (91 invoices), Canada 303.96, France 195.10; total 2,328.60 |
| best-selling genre | **Rock, 826.65**: more than a third of revenue, and the top genre in 22 of 24 countries |
| artists and albums | inner join **347** rows, left join **418**: **71** artists have no album |
| tracks never sold | **1,519**, 43% of the catalogue |
| the join trap | customers joined to invoices: **412 rows for 59 customers** |
| customers above the average spend (39.47) | **22** of 59 |
| tracks with no composer | **977**; `Composer = NULL` finds none of them |

## The playground

| Section | What you do |
|---|---|
| Query playground | write and run any query, or start from an example |
| Join visualizer | switch between six join types; see a Venn diagram, the row count and the result table (works without a kernel) |
| GROUP BY explorer | revenue by country, genre, year, media type or sales agent (works without a kernel) |
| Window functions | a moving average, a running total and month-on-month change (works without a kernel) |
| SQL vs pandas | six questions, each answered both ways, checked to agree |

<details>
<summary><b>Deep dive: NULL and three-valued logic</b></summary>

In SQL, `NULL` means "unknown", and logic with unknowns has three values: true, false and unknown. `NULL = NULL` is not true but **unknown**, because two unknown values may or may not be equal. `WHERE` keeps only rows where the condition is **true**, so rows where it's unknown disappear silently.

Consequences you'll meet:

- `WHERE Composer = NULL` matches nothing; use `IS NULL`.
- `WHERE Composer <> 'AC/DC'` also drops the rows where `Composer` is `NULL`.
- `COUNT(*)` counts rows; `COUNT(Composer)` counts non-`NULL` values; `AVG` and `SUM` skip `NULL`s.
- `x NOT IN (1, 2, NULL)` is never true: if the list contains an unknown, `x` might be equal to it. Anti-joins with `LEFT JOIN ... IS NULL` or `NOT EXISTS` avoid this trap.
- `COALESCE(x, 0)` replaces `NULL` with a default.

pandas is similar but not identical: `NaN == NaN` is `False`, and `sum` and `mean` skip `NaN` by default. Missing values get a lesson of their own next: [M04-04](../04-handling-missing-values/).

</details>

## Summary

- `SELECT ... FROM ... WHERE ... GROUP BY ... HAVING ... ORDER BY ... LIMIT`, run in the order FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT.
- Joins combine tables on keys; check row counts after every join, because rows multiply when keys repeat.
- `LEFT JOIN ... IS NULL` finds what's missing; `WITH` names the steps of a long query; window functions rank, accumulate and look back without collapsing rows.
- Pass user values as parameters (`?`), never by pasting them into the query.
- Use SQL where the data lives, pandas once it's in memory, and DuckDB to run SQL on DataFrames and files.

## Further reading

- [SQLite: SELECT](https://www.sqlite.org/lang_select.html) and [window functions](https://www.sqlite.org/windowfunctions.html).
- [DuckDB documentation](https://duckdb.org/docs/): SQL on pandas DataFrames, CSV and Parquet files.
- pandas: [Comparison with SQL](https://pandas.pydata.org/docs/getting_started/comparison/comparison_with_sql.html).
- [SQLBolt](https://sqlbolt.com/): short interactive SQL lessons in the browser.

## Navigation

← Previous: [M04-02 Getting data: files, APIs, web scraping](../02-getting-data-files-apis-scraping/) · ↑ [M04 Data Wrangling & SQL](../) · Next: [M04-04 Handling missing values](../04-handling-missing-values/) →
