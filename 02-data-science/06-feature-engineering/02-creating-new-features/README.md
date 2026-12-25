# Creating new features

*M06 Feature Engineering · Part 2: Data Science · Lesson 2 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/02-creating-new-features/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/02-creating-new-features/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/02-creating-new-features/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/02-creating-new-features/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • pull **date and time features** out of a timestamp<br>• encode cycles (hours, months) with **sin and cos**, and know when one-hot is better<br>• **bin** numbers into groups, where the shape calls for it<br>• build **interactions** and **polynomial features**, **ratios and differences**<br>• **aggregate by group** (hours into days), and turn **domain knowledge** into features<br>• spot a feature that secretly contains the answer (**target leakage**) |
| **Before you start** | [M06-01 Encoding categorical variables](../01-encoding-categorical-variables/) and [M04-06 Types, duplicates, strings and dates](../../04-data-wrangling/06-types-duplicates-strings-dates/) |
| **Time** | about 80 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Bike Sharing](https://doi.org/10.24432/C5W894) (UCI): every hour of rentals from Capital Bikeshare, Washington D.C., 2011 and 2012, with the weather (17,379 hours; CC BY 4.0), downloaded once and cached, with a simulated stand-in offline |

## The picture

![The 24 hours placed on a circle, coloured by average bike rentals: 8, 17 and 18 o'clock are the busiest, and 23 lies next to 0.](images/hours-on-a-clock.png)

*To a model, hour 23 and hour 0 are far apart. Put on a circle, they're neighbours again.*

## Why it matters

A model can only use what you give it. The same data, described with better columns, can go from a weak model to a good one with no change to the model at all. Making those columns is where knowing the problem pays off most, and where the most damaging mistake (a feature that contains the answer) is easiest to make.

## Intuition

A linear model adds up `weight × column`, so each column can only push the prediction up or down in a straight line. Feature engineering reshapes the data until straight lines are enough: the hour becomes 24 switches (or a point on a clock), "working day" gets its own daily shape, warm weather gets a bigger effect at rush hour than at night. Each new column should tell the model something it couldn't work out from the columns it already has.

The lesson measures every idea with the same **linear regression**, scored by **R²** on whole days it didn't see; [M08](../../../03-machine-learning/08-supervised/) covers both properly.

## Results from the lesson

| Topic | Finding |
|---|---|
| raw columns | the columns as they come, each a plain number: R² 0.324 |
| date parts | an average hour in 2012 had 63% more rentals than in 2011; days of the week differ by about 10%, but working days and weekends have different shapes |
| cycles | the hour alone: as a number 0.155, as sin + cos 0.336, as 3 waves 0.445, one-hot 0.501. The day of the year as sin + cos predicts the temperature with R² 0.76 (as a number: 0.04) |
| binning | 5 hour bins cut where the pattern changes 0.406, 4 equal-width bins 0.301; temperature bins add nothing (0.165 vs 0.163) |
| interactions | hour x working day: 0.501 → 0.634; with the weather, year and month 0.811; adding temperature x hour 0.851 |
| polynomial features | degree-2 weather terms: 0.856; with 50 inputs, degree 3 would make 23,425 columns |
| leakage | adding the number of registered riders (part of the answer) gives R² 0.966: brilliant and useless |
| aggregation | daily totals: counting hours of bad weather in the daytime beats the average weather code (0.825 vs 0.814); each wet daytime hour costs about 203 rentals, a wet night hour 73. 29 October 2012 (Hurricane Sandy) has a single recorded hour |
| domain knowledge | one rush-hour column lifts the raw model from 0.324 to 0.575 (rush hours are 11% of hours, 27% of rentals); predicting log(rentals) takes the full feature set from 0.856 to 0.914 |

## The playground

| Section | What you do |
|---|---|
| Hours on a clock | the hours as points on a circle, sized and coloured by rentals, for each kind of day (works without a kernel) |
| A spiral over the days | rotate a 3D spiral, one turn per day, for two weeks or two months (works without a kernel) |
| How many waves? | slide the number of sin/cos waves and watch the model's working day take shape (works without a kernel) |
| Weather x hour | the daily pattern on cold and hot days, for each kind of day (works without a kernel) |
| Feature builder | choose features, score the model, and see its predictions for one week in September 2012 |

## Exercises

1. Pull the day of the week, weekend, month and year out of the timestamp, and find the busiest month.
2. Put the months on a circle and measure how close December and January are.
3. Build the hour x working day interaction and score it.
4. Aggregate the hours into days, and find the worst complete day.
5. Challenge: your own feature set, reaching R² 0.85 without using the answer.

<details>
<summary><b>Deep dive: why the log of the target helps a linear model here</b></summary>

A linear model's effects **add**: rain subtracts the same number of rentals at 3:00 as at 17:00. But in this data, effects **multiply**: rain removes a share of the rentals, so many at rush hour and almost none at night; growth from 2011 to 2012 added far more rentals at busy hours than at quiet ones. Taking logs turns multiplication into addition, since log(a × b) = log a + log b, so a model of log(rentals) can express "rain removes 40%" with one weight. scikit-learn's `TransformedTargetRegressor` fits the model on `log(1 + rentals)` (the +1 handles zeros) and turns the predictions back into rentals with `exp(x) − 1`, so the R² is still measured in rentals. The same reasoning is behind modelling prices, incomes and populations on a log scale.

</details>

## Summary

- Feature engineering gives the model the right description of the data; here the same linear model went from R² 0.32 to 0.91.
- **Date parts**: year (trend), month and day of year (season), hour, day of week, working day.
- **Cycles**: sin + cos put 23:00 next to 0:00; one-hot is better when the cycle has sharp peaks and you have enough data.
- **Bins** help where the relationship has steps; cut where the pattern changes.
- **Interactions** let one column's effect depend on another; **polynomial** terms let effects bend, but the column count explodes.
- **Aggregations** summarise rows by group, and how you aggregate is a choice; keep a count of the rows in each group.
- **Domain knowledge** gives the biggest wins. Never use a feature you wouldn't have at prediction time.

## Data and citation

Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2(2-3), 113-127 (online 2013). Data set: Fanaee-T, H. (2013). [Bike Sharing](https://doi.org/10.24432/C5W894) [Dataset]. UCI Machine Learning Repository, CC BY 4.0. The data were aggregated from Capital Bikeshare's public trip records, with weather from freemeteo.com. The notebooks convert the stored temperatures, humidity and wind back to their units (°C, %); they don't change the published values otherwise.

## Further reading

- Max Kuhn and Kjell Johnson, [*Feature Engineering and Selection*](https://bookdown.org/max/FES/) (free online): a whole book on the ideas in this module.
- scikit-learn example, [Time-related feature engineering](https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html): the same bike-sharing data, with splines and periodic features.
- Alice Zheng and Amanda Casari, *Feature Engineering for Machine Learning* (O'Reilly, 2018).

## Navigation

← Previous: [M06-01 Encoding categorical variables](../01-encoding-categorical-variables/) · ↑ [M06 Feature Engineering](../) · Next: [M06-03 Text features: bag of words and TF-IDF](../03-bag-of-words-tf-idf/) →
