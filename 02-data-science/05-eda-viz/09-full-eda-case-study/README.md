# Full EDA case study: Beijing's air, 2013 to 2017

*M05 EDA & Visualization · Part 2: Data Science · Lesson 9 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/09-full-eda-case-study/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/09-full-eda-case-study/interactive.ipynb) |
| Exercises (your own EDA) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/09-full-eda-case-study/exercises.ipynb) |
| Worked example | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/05-eda-viz/09-full-eda-case-study/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • run a whole EDA end to end: **brief → get → clean → explore → check → report**<br>• check what a download really contains, and not trust its metadata<br>• make different cleaning decisions for different problems (fill, flag, remove, keep), and log them<br>• explore along the dimensions that matter for the question: time, place, weather<br>• test a finding against objections, including your own cleaning decisions<br>• write a short report whose numbers are computed from the data |
| **Before you start** | the [M04 Data wrangling](../../04-data-wrangling/) lessons and [M05-01](../01-eda-checklist-workflow/) to [M05-08](../08-storytelling-data/) |
| **Time** | about 90 minutes for the lesson; give your own EDA (the exercises) about 2 hours |
| **Compute** | any computer, or Colab (the download is about 8 MB) |
| **Data** | [Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality): hourly pollutants and weather at 12 stations, March 2013 to February 2017, 420,768 rows (CC BY 4.0; a simulated stand-in offline). The exercises use a data set of your choice; the worked example uses New York taxi trips (seaborn's `taxis`, 6,433 trips in March 2019) |

## The picture

![One-page report titled "Beijing's summers got cleaner; its winters didn't": summer PM2.5 falls to 57 and winter PM2.5 is back at 105 in 2016-17, with three key points below.](images/beijing-report.png)

*Four years of hourly measurements from 12 stations, on one page that a busy reader understands.*

## Why it matters

Each earlier lesson practised one step. Real work strings them together, and the hard part is the joins: something you flag while cleaning can change, three steps later, what you're allowed to claim. A finding isn't finished until it has been checked and written down for someone who wasn't there.

## Intuition

Treat the workflow as a loop, not a line. The brief tells you what to explore; exploring tells you what to check; checking sends you back to the data. Here, a flag set during cleaning (PM2.5 recorded above PM10, which is impossible) turned out to mark an unreliable first year, and that moved the start of the comparison and changed the headline.

## Results from the lesson

| Step | Finding |
|---|---|
| get | the zip holds 3 stray files (stock prices from 2018 and a photo) besides the data; the metadata says "no missing values", but 9.2% of rows have a gap |
| clean | 2,837 gaps in PM2.5, 1,653 of them one hour long, the longest 343 hours; filling gaps of up to 3 hours fills 3,454 values; `interpolate(limit=3)` would also fill the start of long gaps; an ozone value of 1,071 repeats 14 times (a glitch) |
| how polluted | the city-wide daily average was above China's limit of 75 µg/m³ on 40% of days, and above the WHO guideline of 15 on 92%; worst day 1 December 2015 (473) |
| when | PM2.5 peaks in December and around 22:00; ozone peaks on summer afternoons (16:00) |
| where and why | wind from the north-west: 51 µg/m³; from the east and south-east: about 102; still air is about four times as polluted as strong wind; the northern suburban stations are cleanest (Dingling 66 vs Dongsi 86) |
| the check | a quarter of the summer and winter hours of 2013-14 have PM2.5 > PM10, and almost none later: comparing from 2013-14, the summer gain is 12% to 25% depending on one cleaning decision; from 2014-15, it's 17% whatever you choose |
| the finding | summer PM2.5 fell 17% from 2014-15 to 2016-17, at all 12 stations and within all 16 wind directions; winters didn't improve |
| worked example (taxis) | cash tips are recorded as 0 on all 1,788 cash trips; half of all card tips are exactly 20% of the bill (the payment screen's button); taxis average about 9 mph during the working day |

## The playground

| Section | What you do |
|---|---|
| Pollutant clock | switch between six pollutants on a month by hour-of-day map (works without a kernel) |
| Wind rose by season | see the wind's effect change through the year (works without a kernel) |
| Station timeline | follow any station's daily PM2.5 against the city average (works without a kernel) |
| Cleaning decisions | change gap filling, the PM2.5 > PM10 rule and the start year, and watch the finding move |
| Ask your own question | pick a measurement, a grouping and a statistic; get the chart and a one-line answer |

<details>
<summary><b>Deep dive: why "interpolate(limit=3)" doesn't mean "fill gaps of up to 3"</b></summary>

`Series.interpolate(limit=n)` fills at most `n` consecutive missing values **in each gap**, starting from the gap's edge; it doesn't skip gaps longer than `n`. So with `limit=3`, a 5-hour gap gets its first 3 hours filled and the last 2 left empty, and a two-week gap gets 3 invented hours. To fill only short gaps, measure each gap first: mark missing values, give each run of missing or present values an id (`(missing != missing.shift()).cumsum()`), count the missing values in each run, and fill only where the run is short. The lesson's `fill_short_gaps` does exactly that. The same run-length idea finds the longest gaps, counts streaks, and splits a time series into episodes.

</details>

## Summary

- A full EDA runs **brief → get → clean → explore → check → report**, and later steps send you back to earlier ones.
- List what you downloaded; count what's missing; check ranges; don't trust labels.
- Different problems need different decisions; log each one with its reason and its effect.
- Look at **when** odd values happen: a cluster can mean a change in how the data were made.
- Test the main finding against measurement, weather (third variables), place, and your own cleaning.
- The report is short, plain, computed from the data, and says what it can't show.

## Data and citation

- Chen, S. (2017). *Beijing Multi-Site Air Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The notebooks download the original zip and don't change the published values; cleaning happens in the notebook.
- The paper that comes with the data: Zhang, S., Guo, B., Dong, A., He, J., Xu, Z., & Chen, S. X. (2017). Cautionary tales on air-quality improvement in Beijing. *Proceedings of the Royal Society A*, 473. https://doi.org/10.1098/rspa.2017.0457.
- The worked example uses seaborn's `taxis` sample data, a subset of New York City taxi trip records.

## Further reading

- Hadley Wickham, Mine Çetinkaya-Rundel and Garrett Grolemund, [*R for Data Science* (2nd edition)](https://r4ds.hadley.nz/), the chapters on exploratory data analysis: the workflow applies in any language.
- Roger D. Peng and Elizabeth Matsui, *The Art of Data Science* (Leanpub): the loop of questions, data and checking.
- The World Health Organization's [air quality guidelines](https://www.who.int/publications/i/item/9789240034228) (2021), for what PM2.5 levels mean for health.

## Navigation

← Previous: [M05-08 Storytelling with data](../08-storytelling-data/) · ↑ [M05 EDA & Visualization](../) · Next module: [M06 Feature engineering](../../06-feature-engineering/) →
