# Regression metrics

*M07 ML Foundations · Part 3: Machine Learning · Lesson 5 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/05-regression-metrics/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/05-regression-metrics/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/05-regression-metrics/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/05-regression-metrics/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • compute and interpret **residuals**, **MAE**, **median absolute error**, **MSE**, **RMSE**, **R²** and **MAPE**<br>• explain why RMSE punishes big errors and MAE doesn't<br>• read **R²** as "better than predicting the average", including negative values<br>• spot when **MAPE** misleads (small true values, over-prediction)<br>• read **residual plots** to find capping, funnels, impossible predictions and regional errors<br>• choose a metric that matches the cost of mistakes |
| **Before you start** | [M07-04 Overfitting, underfitting and bias-variance](../04-overfitting-underfitting-bias-variance/) |
| **Time** | about 60 minutes for the lesson, 50 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | California Housing (20,640 districts, via scikit-learn; a simulated stand-in offline) |

## The picture

![Two error curves for predicting one constant number: the MAE is lowest at the median, the MSE at the mean.](images/mean-or-median.png)

*The metric you choose decides what "best" means: MAE rewards the median, MSE the mean.*

## Why it matters

A model is only as good as the number you use to judge it, and different numbers can crown different winners. RMSE is dominated by a few large misses; MAE treats every dollar of error the same; R² compares the model with predicting the average; MAPE counts errors in percent, and blows up on small values. The metric you choose decides which model you ship, so it should match what a mistake actually costs in your problem. You should choose it before you compare the models.

## Intuition

Every metric starts from the **residuals**, actual minus predicted, and summarises them differently. **MAE** averages their sizes. **MSE** averages their squares, so one error of 10 counts as much as a hundred errors of 1; **RMSE** takes the square root to return to the target's unit. **R²** asks how much of the MSE of "always guess the average" the model removes. **MAPE** divides each error by the true value. No single number shows *where* the model goes wrong, so always plot the residuals too.

## Results from the lesson

Linear regression on California Housing (16,512 training and 4,128 test districts; prices in units of $100,000):

| Topic | Finding |
|---|---|
| MAE | 0.535 (about $53,500); the median absolute error is 0.42 |
| MSE and RMSE | MSE 0.529, RMSE 0.727; RMSE / MAE = 1.36, a sign of some large errors |
| R² | 0.594; always predicting the training average scores −0.0003, the constant 3.0 scores −0.69, and the predictions shifted by +1 score −0.19 |
| MAPE | 32% overall, but 105% on the 125 districts under $60,000 and 30% on the rest |
| comparison | 10 nearest neighbours (scaled) beat linear regression on every metric: MAE 0.427, RMSE 0.625, R² 0.700, MAPE 24% |
| best constant | MAE is smallest at the median (1.78); MSE is smallest at the mean (2.05) |
| residual plot | 185 districts capped at $500,001 sit in a line of positive residuals; 19 predictions are negative and 33 exceed the cap |

## The playground

| Section | What you do |
|---|---|
| One outlier prediction | add an error of up to $5 million to one prediction; watch each metric on 4,128 districts and on 100 (works without a kernel) |
| Shift and blur the predictions | shift every prediction and add noise; watch R² go negative and MAPE treat over- and under-prediction differently |
| Residual explorer | plot both models' residuals against any feature (works without a kernel) |
| Errors on the map | see which districts each model over- or under-predicts (works without a kernel) |
| Quiz: which metric? | seven scenarios: pick the metric that fits |

## Exercises

1. Write MAE, RMSE and R² from scratch and check them against scikit-learn.
2. Build a comparison table for three models and find the winners.
3. The MAPE trap: compare cheap districts with the rest (67% vs 23% MAPE).
4. Find the best single constant for MAE (the median) and for MSE (the mean).
5. Measure what the capped districts do to the metrics (R² 0.700 with them, 0.667 without).
6. Challenge: train on the log of the price, and see that it wins on MAPE but loses on RMSE until its predictions are clipped.

## Choosing at a glance

| If mistakes cost... | Use | Report as well |
|---|---|---|
| in proportion to their size | MAE | RMSE |
| far more when they're large | RMSE | MAE |
| in proportion to the true value, and all targets are well above 0 | MAPE | MAE |
| you need one number for comparing models on the same data | R² | RMSE |
| you want a typical error that outliers can't move | median absolute error | MAE |

<details>
<summary><b>Deep dive: why MAE rewards the median and MSE rewards the mean</b></summary>

Suppose you must predict the same number c for every district. The MSE is (1/n) Σ (yᵢ − c)². Its derivative with respect to c is −(2/n) Σ (yᵢ − c), which is zero exactly when c = (1/n) Σ yᵢ, the **mean**. So a model trained to minimise squared error is pulled towards conditional **means**.

The MAE is (1/n) Σ |yᵢ − c|. Moving c up by a small step increases the error of every point below c and decreases the error of every point above it, each by the same step. The total stops falling when as many points lie above c as below: at the **median**. This is why MAE is robust: moving the largest value further away changes the mean, but not the median.

R² follows from the same idea: R² = 1 − MSE(model) / MSE(mean), where MSE(mean) is the variance of the test targets. It is 1 for perfect predictions and 0 for always predicting the mean, and it is negative for anything worse than that. Because the denominator is the test set's variance, the same model gets different R² values on test sets with different spreads. Compare R² only on the same data.

MAPE is lopsided for a related reason. An under-prediction can cost at most 100% (predicting 0), but an over-prediction has no limit, so a model tuned for MAPE learns to predict low. Training on log prices has a similar effect (it aims at a geometric mean, which is lower than the ordinary mean), and that's why the log model in the challenge exercise wins on MAPE.

</details>

## Summary

- **Residuals** (actual − predicted) are where every metric starts; plot them.
- **MAE** (0.535 here, about $53,500): the average absolute error; robust; rewards the median.
- **RMSE** (0.727): punishes big errors; RMSE ≥ MAE always; rewards the mean. **MSE** is its square.
- **R²** (0.594): compared with predicting the average; can be negative; depends on the test set.
- **MAPE** (32%): errors in percent; explodes for small true values and favours under-prediction.
- Choose the metric from the cost of mistakes, before comparing models, and always compare with a baseline.

## Data and citation

- Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291-297. The California Housing data, from the 1990 US census, via scikit-learn's `fetch_california_housing`.

## Further reading

- scikit-learn, [Regression metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics): definitions and examples of every metric in the lesson.
- Rob J. Hyndman and George Athanasopoulos, *Forecasting: Principles and Practice* (3rd ed.), section 5.8, "[Evaluating point forecast accuracy](https://otexts.com/fpp3/accuracy.html)": scale-dependent and percentage errors, and the problems with MAPE.
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani, *An Introduction to Statistical Learning*, section 3.1.3 (assessing the accuracy of a model: RSE and R²); free at [statlearning.com](https://www.statlearning.com/).

## Navigation

← Previous: [M07-04 Overfitting, underfitting and bias-variance](../04-overfitting-underfitting-bias-variance/) · ↑ [M07 ML Foundations](../) · Next: [M07-06 Classification metrics](../06-classification-metrics/) →
