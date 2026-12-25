# Capstone: End-to-end EDA and data story

*Part 2: Data Science · Capstone project*

| Notebook | Open |
|---|---|
| Starter (scaffolding with TODOs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/capstone/starter.ipynb) |
| Reference solution (one complete worked answer) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/capstone/reference_solution.ipynb) |

## The brief

Take a **messy real data set**, clean it, explore it, engineer features, and present **3 to 5 key findings as a data story**, with interactive and 3D visuals where they help.

This isn't a normal lesson: **you make the decisions**. The starter notebook gives you a data loader, five milestones with checkpoints, and a story template, but no step-by-step code. The reference solution shows one good answer; open it only after you've tried.

| | |
|---|---|
| **Skills** | everything from [M04 Data Wrangling & SQL](../04-data-wrangling/), [M05 EDA & Visualization](../05-eda-viz/) and [M06 Feature Engineering](../06-feature-engineering/) |
| **Time** | about 8-12 hours, over several sessions |
| **Compute** | any laptop or free Google Colab; the suggested data is about 15 MB |
| **Deliverables** | your completed notebook, ending with a one-page data story (3 to 5 findings, each with one chart and a few sentences) |

## Goals

By the end you will have:

1. worked out what one row of a real data set means, and turned curiosity into **specific questions**
2. found and handled the traps a tidy-looking table hides: **aggregate rows mixed with real ones, totals that don't add up, zeros that mean "missing", coverage that changes over time**, and written down each decision with its reason
3. explored distributions, trends and relationships, and recorded observations backed by numbers
4. engineered the features your story needs: ratios, changes between years, groups joined from another table, flags
5. chosen your strongest findings and presented them with **titles that state the finding**, interactive charts where exploring adds something, and 3D only where the third dimension earns its place
6. been honest about what the data can't tell you

## Milestones

| # | Milestone | You'll use | Checkpoint |
|---|---|---|---|
| 1 | **Understand the data**: what a row is, the columns and units you need, 3 to 5 questions | [EDA checklist](../05-eda-viz/01-eda-checklist-workflow/), [the data science lifecycle](../04-data-wrangling/01-data-science-lifecycle-roles/) | you can say what a row is, name your columns with units, and list your questions |
| 2 | **Clean it**: separate aggregates from countries, check totals, zeros vs missing, coverage by year | [missing values](../04-data-wrangling/04-handling-missing-values/), [types, duplicates, strings and dates](../04-data-wrangling/06-types-duplicates-strings-dates/) | a clean table plus a list of decisions with reasons |
| 3 | **Explore**: one variable at a time, trends over time, relationships | [univariate](../05-eda-viz/02-univariate-analysis/), [bivariate and multivariate](../05-eda-viz/03-bivariate-multivariate-analysis/), [outliers](../04-data-wrangling/05-detecting-handling-outliers/), [choosing the right chart](../05-eda-viz/04-choosing-right-chart/) | at least 5 written observations, each backed by a number or chart |
| 4 | **Engineer features**: ratios, changes, joined groups, flags | [creating new features](../06-feature-engineering/02-creating-new-features/), [tidy data and reshaping](../04-data-wrangling/08-tidy-data-reshaping/) | each new column has a one-line definition and has been checked by hand |
| 5 | **The data story**: 3 to 5 findings, one chart and a few sentences each, then the one-page summary and self-assessment | [storytelling with data](../05-eda-viz/08-storytelling-data/), [interactive Plotly](../05-eda-viz/06-interactive-visualization-plotly/), [3D visualisation](../05-eda-viz/07-3d-visualization/), [best practices](../05-eda-viz/05-visualization-best-practices/) | a reader can state your headline and your main numbers after one read |

For a model of a whole EDA from start to finish, see the [M05-09 case study](../05-eda-viz/09-full-eda-case-study/).

## Datasets

**Suggested: Our World in Data's CO₂ emissions data** ([github.com/owid/co2-data](https://github.com/owid/co2-data); Hannah Ritchie, Pablo Rosado, Max Roser and others; licence **CC BY 4.0**). Annual CO₂ emissions for every country and many regions from 1750 to 2025, with population, GDP, emissions by fuel, consumption-based (trade-adjusted) emissions and cumulative totals: 79 columns, about 56,000 rows. The emissions figures come mainly from the **Global Carbon Budget** (Global Carbon Project), GDP from the **Maddison Project Database** (Bolt and van Zanden), and population from Our World in Data's population series; the [codebook](https://github.com/owid/co2-data/blob/master/owid-co2-codebook.csv) gives the source of every column. The repository was archived in 2026, so this copy is a fixed snapshot; newer versions are on the [Our World in Data dataset page](https://ourworldindata.org/datasets/emissions/owid-co2). The starter's `load_co2()` downloads it once and caches it; without internet it builds a clearly labelled simulated stand-in for practice.

It looks tidy, but it isn't: regions, income groups and "World" sit in the same column as countries; one real country has no ISO code; the countries don't add up to the World total; early zeros often mean "no records"; GDP stops in 2022; and consumption-based figures cover only about 120 countries from 1990.

**Alternatives** (if you prefer another topic):

- **Inside Airbnb** ([insideairbnb.com/get-the-data](https://insideairbnb.com/get-the-data/), CC BY 4.0): listings for a city such as New York, with prices, room types, neighbourhoods, reviews and coordinates. Messy in useful ways: prices stored as text with "$", extreme prices, missing reviews, free-text amenities. Example questions: what drives price, and how do neighbourhoods differ? Maps and a 3D price surface over latitude and longitude work well.
- **World Bank World Development Indicators** ([data.worldbank.org](https://data.worldbank.org/), CC BY 4.0): hundreds of indicators per country and year, in a wide format that needs reshaping, with aggregates mixed in (the same trap as the CO₂ data).
- **No download needed**: Plotly's `px.data.gapminder()` (life expectancy, population and GDP per person, 142 countries, 1952-2007) or seaborn's `taxis` (6,433 New York taxi trips with times, fares, tips and zones: engineer trip duration, speed and tip percentage).

## Self-assessment rubric

Score each row from 1 to 4; 15 or more out of 20 is a strong project.

| Criterion | 1: beginning | 2: developing | 3: proficient | 4: excellent |
|---|---|---|---|---|
| **Data understanding and cleaning** | data used as loaded | some problems found, decisions not explained | the main traps found and handled, each decision justified | as 3, plus checks that the cleaning worked (totals, coverage, a few values by hand) |
| **Exploration** | a few unconnected charts | charts without written observations | distributions, trends and relationships, with observations backed by numbers | as 3, plus follow-up questions that led somewhere |
| **Feature engineering** | none | new columns without definitions or checks | features that serve the questions, defined and checked by hand | as 3, plus a join or reshaping, and a feature that changes the story |
| **Visual story** | default charts, topic titles | readable charts, but no clear findings | 3 to 5 findings, each with one clear chart whose title states it | as 3, with interaction and 3D used where they add meaning, not decoration |
| **Communication and honesty** | no numbers, or numbers without units | numbers, but claims beyond the data | numbers with units; limitations stated | as 3, plus a headline and "so what" a non-specialist could act on, without causal overclaiming |

## Tips

- **Look for the aggregates first.** In any data set of places, groups or products, check whether totals sit next to the rows they summarise. Summing everything counts them twice.
- **Check that totals add up.** If the parts don't match the whole, find out why before you trust either.
- **Write down every decision** (which rows, which years, which columns) and why. It makes the story defensible and saves you time later.
- **Totals and rates tell different stories.** Always ask "per what?": per country, per person, per dollar.
- **Many quick charts, few polished ones.** Explore broadly, then polish only the 3 to 5 charts that carry the story.
- **State the finding in the title**, and keep the chart to what supports it.

## What the reference solution found

The [reference solution](reference_solution.ipynb) asks who emits the world's CO₂ and whether anyone is cutting it. After separating 224 countries (including Kosovo, which has no ISO code) from 35 aggregates and international transport, it finds:
1. World emissions reached about **39 billion tonnes in 2025, 71% above 1990**, with coal still the largest source and emissions per person flat at about 4.7 tonnes since 2011.
2. **China** has been the largest annual emitter since 2006 (about 32% of the total today), but the **US** has emitted the most since 1750 (about 23%).
3. Emissions per person rise with income (correlation of the logs 0.91 in 2022); countries above 10 tonnes per person hold **9% of the people and 27% of the emissions**.
4. **42 of 153 countries** grew their economies and cut their emissions between 2005 and 2022, and 29 of the 36 with trade data did so even counting imports.

It shows these with an animated wealth-and-emissions scatter and a rotatable 3D path of each country through wealth, emissions and time. Your answer may differ and still be excellent.

## Navigation

← Back to [Part 2: Data Science](../) · Last lesson: [M06-06 Dimensionality reduction with PCA in practice](../06-feature-engineering/06-pca-in-practice/) · Next part: [Part 3: Machine Learning](../../03-machine-learning/) →
