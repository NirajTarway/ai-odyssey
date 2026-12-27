# Gradient Boosting: XGBoost and LightGBM

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 9 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/09-gradient-boosting-xgboost-lightgbm/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • build gradient boosting **from scratch**, and match scikit-learn<br>• explain what is "gradient" about it<br>• balance **learning rate** and **number of trees** with early stopping<br>• use scikit-learn, **XGBoost** and **LightGBM**, and translate their settings<br>• look inside a boosted model with partial dependence<br>• decide whether **stacking** is worth the trouble |
| **Before you start** | [M03-07 Gradient descent](../../../01-math/03-calculus/07-gradient-descent/), [M08-07 Decision trees](../07-decision-trees/), [M08-08 Random forests](../08-bagging-random-forests/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Ames Housing](https://www.openml.org/d/43926) (2,930 houses, 80 columns; De Cock, 2011). Without internet, a simulated stand-in, and the notebooks say so |

## The picture

![Five charts of the same sales data. The prediction starts as a flat line and follows the curve more closely after 1, 3, 10 and 100 small trees; below, the errors that are left shrink towards zero.](images/round-by-round.png)

*Top: the prediction after 0, 1, 3, 10 and 100 small trees. Bottom: what is still wrong, which is what the next tree is trained on.*

## Why it matters

For data in tables, gradient boosting is the method to beat. It wins many competitions on such data and runs behind search rankings, fraud checks and price predictions. A well-known comparison with deep learning on medium-sized tables (Grinsztajn et al., 2022) found tree ensembles ahead, for a fraction of the computing time. On small tables, pretrained networks such as TabPFN (2025) have become serious rivals.

## Intuition

Think of a golfer. The first stroke covers most of the distance. The second starts from where the ball **landed** and only deals with what is left. Each further stroke is smaller. Nobody goes back to the tee.

Boosting plays the same way. The first small tree gives a rough answer. The second is trained on the errors of the first, the third on what the first two together still get wrong. To avoid overshooting, only a part of each correction is accepted: the **learning rate**.

Compare the random forest: there, a hundred golfers each play the whole hole on their own, and you take the average position.

```mermaid
flowchart LR
    A["start:<br/>the average"] --> B["residuals:<br/>truth − prediction"]
    B --> C["fit a small tree<br/>to the residuals"]
    C --> D["add a part of it:<br/>learning rate × tree"]
    D --> E{"validation error<br/>still falling?"}
    E -- yes --> B
    E -- no --> F["stop: keep the<br/>best number of trees"]
```

## Definition and formula

$$F_m(x) = F_{m-1}(x) + \eta \, h_m(x), \qquad h_m \text{ is fitted to } -\frac{\partial L(y, F)}{\partial F}\Big|_{F = F_{m-1}(x)}$$

| Symbol | Meaning |
|---|---|
| $F_m$ | the prediction after $m$ trees; $F_0$ is a constant, such as the mean |
| $h_m$ | the $m$-th small tree |
| $\eta$ | the learning rate, typically 0.02 to 0.1 |
| $L$ | the loss; for the squared error, the negative gradient is the **residual** $y - F$ |

For yes/no questions $F$ is the log-odds, and each tree is fitted to $y - p$: truth minus probability.

## Results from the lesson

| Topic | Finding |
|---|---|
| a curve from small trees | error 9.5 with the average alone; 3.7 after 3 trees, 1.4 after 10, 0.5 after 100 (by then it learns noise) |
| from scratch | identical to scikit-learn on all training houses |
| learning rate | rate 1.0: best error 0.195 after 10 trees; rate 0.1: 0.140 after about 460; rate 0.03: 0.135 after about 970 |
| house prices (cross-validation) | random forest about 0.145, ridge 0.137, boosting with defaults 0.125, tuned 0.121 to 0.124 |
| the libraries | scikit-learn, XGBoost and LightGBM within 0.003 of each other |
| partial dependence | from the smallest to the largest living area, the predicted price rises by almost 40%; the month of sale does nothing |
| stacking | ridge + forest + boosting: no better than boosting alone, since their mistakes are too alike |

The errors are for the logarithm of the price: 0.12 means about 12% off.

![Four curves of the test error against the number of trees, one for each learning rate. With rate 1.0 the error soon stops falling and rises; with 0.1 and 0.03 it falls more slowly but gets lower.](images/learning-rates.png)

*Large steps are quick and end badly, small steps are slow and get further. Unlike in a random forest, too many trees make the result worse.*

## The playground

| Section | What you do |
|---|---|
| Round by round | watch each new tree chase what is left over (works without a kernel) |
| The landscape of settings | rotate the error over learning rate and number of trees (works without a kernel) |
| A boundary takes shape | boost a classifier in 3D, from undecided to overconfident (works without a kernel) |
| Boosting against the forest | add wrong labels and see who suffers (works without a kernel) |
| Your own boosting machine | tune three settings on house prices |
| **Boosting, live** | press ▶: each small tree learns what is still wrong |
| Quiz: correcting mistakes | seven questions |

## Exercises

1. Two rounds of boosting by hand, with six houses.
2. When to stop: patience, and what too little of it costs.
3. Boosting for yes and no, from scratch.
4. Are the category columns worth it? About 20% less error.
5. A rule the model must obey: a larger house may never be cheaper.
6. Challenge: an honest price range that really covers 80% of the houses.

## Choosing at a glance

| If... | Then |
|---|---|
| a table with many columns, and accuracy counts | gradient boosting with early stopping |
| you need a good result in five minutes | a random forest, or boosting with default settings |
| the labels contain many mistakes | few trees and strong early stopping, or a random forest |
| a few hundred rows | start with linear models; boosting easily overfits. TabPFN is worth a try |
| a rule must hold (more income, never a lower score) | a monotonic constraint |
| you need a range, not a number | quantile loss or held-out errors (the challenge) |
| images, sound, text | neural networks (Part 4) |

<details>
<summary><b>Deep dive: what XGBoost added</b></summary>

Classic boosting uses only the slope of the loss. XGBoost also uses the curvature. For each case $i$, let $g_i$ be the first derivative of the loss and $h_i$ the second. The best value for a leaf is then

$$w = -\frac{\sum g_i}{\sum h_i + \lambda}$$

and a split into left and right gains

$$\text{gain} = \frac{1}{2}\left[\frac{(\sum_L g_i)^2}{\sum_L h_i + \lambda} + \frac{(\sum_R g_i)^2}{\sum_R h_i + \lambda} - \frac{(\sum g_i)^2}{\sum h_i + \lambda}\right] - \gamma$$

- For the squared error, $g_i = F_i - y_i$ and $h_i = 1$. With $\lambda = 0$ the leaf value is simply the mean residual, as in the lesson.
- $\lambda$ (`reg_lambda`) pulls the leaf values towards 0, most of all in small leaves. $\gamma$ (`gamma`) is the price of a split: if the gain is smaller, there's no split.
- For the log loss, $h_i = p_i(1 - p_i)$: cases about which the model is already sure hardly count.

**Histograms** make it fast. LightGBM (and today also XGBoost and scikit-learn's `Hist...` models) puts every feature into at most about 255 bins first. Finding the best split then means adding up a few hundred bins instead of sorting all rows.

</details>

## Summary

- Boosting adds small trees one after the other; each corrects what the ones before still get wrong.
- "Gradient" means: each tree is a step of gradient descent on the predictions. Swap the loss and you solve another problem.
- A small learning rate, many trees and early stopping belong together. Too many trees overfit.
- scikit-learn, XGBoost and LightGBM give nearly the same quality. Choose by convenience.
- Stacking helps only when the members make different mistakes.

## Data and citation

- De Cock, D. (2011). [Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project](https://jse.amstat.org/v19n3/decock.pdf). *Journal of Statistics Education*, 19(3). Via OpenML ([dataset 43926](https://www.openml.org/d/43926)).

## Further reading

- Jerome Friedman (2001), Greedy function approximation: a gradient boosting machine, *The Annals of Statistics* 29, 1189-1232.
- Tianqi Chen and Carlos Guestrin (2016), [XGBoost: a scalable tree boosting system](https://arxiv.org/abs/1603.02754).
- Guolin Ke and others (2017), LightGBM: a highly efficient gradient boosting decision tree, *NeurIPS 30*.
- Léo Grinsztajn, Edouard Oyallon and Gaël Varoquaux (2022), [Why do tree-based models still outperform deep learning on typical tabular data?](https://arxiv.org/abs/2207.08815)
- Noah Hollmann and others (2025), [Accurate predictions on small data with a tabular foundation model](https://doi.org/10.1038/s41586-024-08328-6), *Nature* 637, 319-326.
- XGBoost, [Introduction to boosted trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html): the formulas of the deep dive, step by step.
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., section 8.2 (free online).

## Navigation

← Previous: [M08-08 Bagging and random forests](../08-bagging-random-forests/) · ↑ [M08 Supervised Learning](../) · Next: [M08-10 Handling imbalanced data](../10-handling-imbalanced-data/) →
