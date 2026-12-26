# Time Series Analysis and Forecasting

*M10 Applied ML & Ethics · Part 3: Machine Learning · Lesson 1 of 5*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/01-time-series-analysis-forecasting/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • split a series into **trend**, **season** and rest<br>• read an **autocorrelation** plot, and avoid false connections between series with trends<br>• forecast with baselines, **SARIMA**, exponential smoothing and boosting with **lag features**<br>• give a range, and check whether it's honest<br>• **backtest** from many starting points without looking into the future |
| **Before you start** | [M07-03 splits](../../07-ml-foundations/03-train-validation-test-splits/), [M08-09 boosting](../../08-supervised/09-gradient-boosting-xgboost-lightgbm/) |
| **Time** | about 70 minutes for the lesson, 75 for the exercises |
| **Compute** | any computer, or Colab (each notebook runs in 1 to 2 minutes) |
| **Data** | airline passengers 1949-1960 (144 months), and two years of hourly bike rentals in Washington, D.C. ([UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)). Without internet, simulated series replace them, and the notebooks say so |

## The picture

![Bar chart of forecast errors for bike rentals one day ahead. A four-week mean reaches 55. Boosting with the calendar only is worse, at 98; past values, monthly retraining and ratios bring it down to 46. A cheating model with the hour before reaches 31.](images/what-helps-a-forecast.png)

*Forecasting tomorrow's bike rentals. A plain average is hard to beat, and the best-looking bar uses numbers that nobody would have in time.*

## Why it matters

Staff, stock, electricity, beds in a hospital: planning means forecasting. Time series look like ordinary tables, but they break two habits you've learned. The rows aren't independent, and a random split lets the model peek into the future. Many impressive forecasting results in reports are nothing but such a peek.

## Intuition

Think of tomorrow's temperature. You use three things without noticing: the **time of year** (season), whether the last years were getting warmer (trend), and **today's weather** (memory: tomorrow resembles today). What's left over, nobody can predict.

A forecaster stands on a train that moves backwards into the future: you see where you've been, never where you're going. Any method that does better than that is cheating.

## Definitions

| Word | Meaning |
|---|---|
| **trend, season, rest** | slow change; a pattern that repeats after a fixed time; what remains |
| **autocorrelation** | correlation of a series with itself, shifted by $k$ steps (**lag** $k$) |
| **stationary** | mean, spread and memory don't change over time |
| **differencing** | using changes instead of values: $y_t - y_{t-1}$ |
| **seasonal naive** | the forecast "same as one season ago": the baseline to beat |
| **horizon** | how far ahead you forecast |
| **backtest** | repeat the forecast from many past dates, each time with only the data known then |

## Results from the lesson

| One day ahead: bike rentals per hour, July to December 2012 | Average error |
|---|---|
| same hour last week | 66 |
| same hour, mean of 4 weeks | 55 |
| boosting, calendar only | 98 |
| boosting, calendar + past values | 56 |
| + retrained every month | 51 |
| + ratios to the current level instead of numbers | **46** |
| + the weather, if we knew it in advance | 40 |
| *cheating: rentals of the hour before* | *31* |

A plain average is hard to beat. The cheating row looks best, and no one could ever use it.

| Airline passengers | Last 24 months | 13 starting points, 12 months ahead |
|---|---|---|
| last year + growth | 11% | 5.9% |
| SARIMA | 8% | **3.9%** |
| exponential smoothing | **6%** | 4.0% |

![Forecast and reality for two weeks. In the ordinary week the forecast follows the rush hours. In the last week of October 2012 the rentals drop to zero while the forecast shows a normal Monday.](images/and-then-came-sandy.png)

*An ordinary week, and the week of Hurricane Sandy. The model's range covers what it has seen before, and nothing else.*

## The playground

| Section | What you do |
|---|---|
| Build a series from its parts | switch trend, season and rest on and off (works without a kernel) |
| How far can you see? | move the horizon and watch the fan open (works without a kernel) |
| Travel through time | forecast from 13 different dates (works without a kernel) |
| The city's heartbeat in 3D | bike rentals by hour and weekday, month after month (works without a kernel) |
| Lag lab | choose features, honest or cheating |
| Quiz | seven questions |

## Exercises

1. The memory of a series: autocorrelation from scratch.
2. The trend without the season.
3. Spot the time travellers: which features are known in time?
4. An autoregressive model by hand.
5. A fair race over 60 starting points.
6. Challenge: tomorrow's bikes.

## Choosing at a glance

```mermaid
flowchart TD
    A["a series to forecast"] --> B["plot it: trend? season? breaks?"]
    B --> C["baseline: same time last season,<br/>mean of the last weeks"]
    C --> D{"what do you have?"}
    D -- "one regular series" --> E["exponential smoothing,<br/>SARIMA"]
    D -- "calendar, prices, weather,<br/>or many series" --> F["boosting with lag features;<br/>ratios if the level grows"]
    E --> G["backtest from many dates,<br/>only with what was known then"]
    F --> G
    G --> H{"better than<br/>the baseline?"}
    H -- no --> C
    H -- yes --> I["forecast + range;<br/>retrain and monitor"]
```

<details>
<summary><b>Deep dive: what (0,1,1)(0,1,1)₁₂ means</b></summary>

Let $z_t = \ln y_t$, and let $w_t$ be the series after both differences:

$$w_t = (z_t - z_{t-1}) - (z_{t-12} - z_{t-13})$$

In words: this month's change, compared with the change in the same month last year. The airline model says that $w_t$ consists of surprises $\varepsilon_t$ only, today's and three old ones:

$$w_t = \varepsilon_t + \theta\, \varepsilon_{t-1} + \Theta\, \varepsilon_{t-12} + \theta\Theta\, \varepsilon_{t-13}$$

With $\theta = -0.34$ and $\Theta = -0.54$ for the training years, about a third of last month's surprise and half of last year's are taken back: they were partly luck.

**Why the fan opens.** To get from $w$ back to $z$, the surprises are summed up. After $h$ steps, the variance contains a sum of about $h$ terms, so the width of the range grows roughly like $\sqrt h$, with a jump after every full year.

**Connection to exponential smoothing.** The simple exponential smoothing forecast $\ell_t = \alpha y_t + (1 - \alpha)\ell_{t-1}$ is exactly the forecast of an ARIMA(0,1,1) model with $\theta = \alpha - 1$. Two schools, one formula.

</details>

## Summary

- Look at the series first: trend, season, rest.
- Series with trends seem related even when they aren't. Compare changes.
- Seasonal naive first. A model has to beat it in a backtest.
- Only use what is known at the time of the forecast. Never shuffle.
- Trees can't grow beyond what they've seen: use ratios or differences.
- Give a range, and expect the unexpected.

## Data and citation

- Airline passengers: Box, G. E. P., & Jenkins, G. M. (1970), *Time Series Analysis: Forecasting and Control*, series G; loaded with seaborn.
- Bike Sharing: Fanaee-T, H. (2013). UCI Machine Learning Repository. [DOI 10.24432/C5W894](https://doi.org/10.24432/C5W894). CC BY 4.0.

## Further reading

- Rob Hyndman and George Athanasopoulos (2021), [*Forecasting: Principles and Practice*](https://otexts.com/fpp3/): free online.
- Clive Granger and Paul Newbold (1974), Spurious regressions in econometrics, *Journal of Econometrics* 2, 111-120.
- Spyros Makridakis, Evangelos Spiliotis and Vassilios Assimakopoulos (2022), M5 accuracy competition, *International Journal of Forecasting* 38, 1346-1364.
- [statsmodels: time series analysis](https://www.statsmodels.org/stable/tsa.html).

## Navigation

← Previous: [M09-06 Association rules](../../09-unsupervised/06-association-rules-market-basket/) · ↑ [M10 Applied ML & Ethics](../) · Next: [M10-02 Recommender systems](../02-recommender-systems/) →
