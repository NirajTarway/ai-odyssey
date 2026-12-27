# Bagging and Random Forests

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 8 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/08-bagging-random-forests/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/08-bagging-random-forests/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/08-bagging-random-forests/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/08-bagging-random-forests/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain why a vote of mediocre models can be good, and what spoils it<br>• build **bagging** from scratch<br>• see how **random features** make trees less alike<br>• use the **out-of-bag** score as free validation<br>• tune a forest and compare it honestly with simpler models<br>• spot a misleading feature importance, and replace it with **permutation importance** |
| **Before you start** | [M01-27 Bootstrapping](../../../01-math/01-statistics/27-bootstrapping-permutation-tests/), [M06-05 Feature selection](../../../02-data-science/06-feature-engineering/05-feature-selection/), [M08-07 Decision trees](../07-decision-trees/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Adult](https://doi.org/10.24432/C5XW20) (32,561 people from the 1994 US census; Becker and Kohavi). Without internet, a simulated stand-in, and the notebooks say so |

## The picture

![Three maps of the same two half-moons. One tree draws hard red and blue rectangles, ten trees blend them, and two hundred trees give a soft curved border.](images/from-one-tree-to-a-forest.png)

*One tree, ten trees, two hundred trees. Nobody taught the forest to draw curves: they appear when many different staircases are averaged.*

## Why it matters

A random forest is the model to try when you have a table of data and little time. It works well with its default settings, needs no scaling, copes with odd feature types, and brings its own validation score. The idea behind it reaches further than trees: **combine models that make different mistakes**. Winning solutions in machine learning competitions nearly always do.

## Intuition

At a fair, people guess the weight of an ox. Single guesses are far off, some too high and some too low. The average of all guesses is remarkably close, because the errors cancel. In 1907 Francis Galton reported exactly this from a contest with nearly 800 guesses.

It only works if people guess on their own. If everyone copies the first guess, a thousand guesses are worth no more than one. So a random forest does two things to keep its trees from copying each other: each tree sees a different random sample of the rows, and at each question it may only look at a few random features.

## Definition and formula

Average $B$ predictions, each with variance $\sigma^2$, any two of them with correlation $\rho$:

$$\text{variance of the average} = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2$$

| Symbol or word | Meaning |
|---|---|
| $B$ | the number of trees: shrinks the second part towards 0 |
| $\rho$ | how alike the trees are: sets a floor that more trees can't break |
| **bagging** | bootstrap aggregating: each tree gets a sample of the rows, drawn with replacement |
| **random features** | each question may only choose among a few randomly picked features (`max_features`) |
| **out of the bag** | the rows a tree's sample missed: about $1/e \approx 37\%$ |

## Results from the lesson

| Topic | Finding |
|---|---|
| a jury, each right 60% of the time | 101 independent voters: 97.9% right; with correlation 0.3 only 67.5% |
| bagging from scratch | single trees 0.806, the average of 100 trees 0.851 |
| random features | two trees become less alike (correlation 0.52 → 0.49), the forest improves from 0.852 to 0.858 |
| out-of-bag score | 0.849, against 0.858 on the test set |
| the comparison | full tree 0.813, logistic regression 0.856, default forest 0.856, forest with leaves of 5 or more 0.860 |
| feature importance | a survey weight without meaning ranks **first** by impurity and **last** by permutation |
| removing that column | hurts the forest of full trees, because it supplied useful randomness; with larger leaves it makes no difference |

![Two bar charts of feature importance. By impurity, the survey weight fnlwgt, in red, is at the top. By permutation, it's at the bottom, and capital gain and marital status lead.](images/two-importances.png)

*The same forest, two answers. The red bar is a survey weight that says nothing about income. Impurity importance puts it first; permutation importance, measured on unseen people, puts it last.*

## The playground

| Section | What you do |
|---|---|
| Build a jury | change how good the voters are and how alike they think (works without a kernel) |
| In the bag, out of the bag | draw bootstrap samples and see who's left out (works without a kernel) |
| Add trees one by one | watch a jagged boundary smooth out (works without a kernel) |
| The probability landscape | rotate a forest in 3D and smooth it with the leaf size (works without a kernel) |
| Fool the importances | add noise and copies, and see which measure falls for it |
| **The forest grows, live** | press ▶: tree after tree joins the vote |
| Quiz: crowds and trees | seven questions |

## Exercises

1. Three juries: how voting amplifies skill, and the lack of it.
2. How many trees judge a row?
3. Bagging with your own hands, out-of-bag score included.
4. Tune the leaf size without a validation set.
5. The copies that hide each other: education is worth 3.9 points, or nothing.
6. Challenge: a forest that fits in 20,000 nodes, 4% of the default, and still beats it.

## Choosing at a glance

| If... | Then |
|---|---|
| a new table of data, little time | a random forest with 200 to 500 trees, next to a simple baseline |
| probabilities matter | `min_samples_leaf` of 3 to 10 |
| the model must be small or fast | `max_leaf_nodes`, fewer trees |
| you want the last bit of accuracy | gradient boosting (M08-09) |
| every decision must be explained | a small tree or logistic regression |
| rows belong to groups or follow time | don't trust the out-of-bag score; use grouped or time-based folds |

<details>
<summary><b>Deep dive: where the variance formula comes from</b></summary>

Let $T_1, \dots, T_B$ be the predictions of the trees for one case, each with variance $\sigma^2$, and let any two have covariance $\rho\sigma^2$. The variance of a sum is the sum of all variances and covariances (M01-11):

$$\text{Var}\!\left(\frac{1}{B}\sum_b T_b\right) = \frac{1}{B^2}\Big(\underbrace{B\,\sigma^2}_{\text{each with itself}} + \underbrace{B(B-1)\,\rho\,\sigma^2}_{\text{all pairs}}\Big) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2$$

As $B$ grows, the variance settles at $\rho\sigma^2$. This explains three facts at once:

- **More trees never overfit.** They only bring the forest closer to its limit, the average over infinitely many trees.
- **Full trees are welcome.** Averaging doesn't change the bias, so you want trees with low bias, and let the average deal with the variance. (With noisy labels, slightly larger leaves still help, as in this lesson.)
- **Bagging does little for a stable model.** Bagged linear regressions are nearly identical ($\rho$ close to 1), so there's nothing to cancel.

Random features lower $\rho$ at the price of a slightly larger bias for each tree. `max_features` sets the balance.

</details>

## Summary

- Averaging many overfitted trees cancels the mistakes they don't share. It works as far as their mistakes differ.
- Bagging resamples the rows; a random forest also limits each question to a few random features.
- Each tree misses about 37% of the rows, which gives the out-of-bag score for free.
- More trees never overfit. Tune `min_samples_leaf` and `max_features`.
- Impurity importance favours columns with many values. Use permutation importance on held-out data, and shuffle related columns together.

## Data and citation

- Becker, B., & Kohavi, R. (1996). [Adult](https://doi.org/10.24432/C5XW20). UCI Machine Learning Repository, CC BY 4.0.

## Further reading

- Leo Breiman (1996), Bagging predictors, *Machine Learning* 24, 123-140.
- Leo Breiman (2001), Random forests, *Machine Learning* 45, 5-32.
- Carolin Strobl and others (2007), Bias in random forest variable importance measures, *BMC Bioinformatics* 8, 25.
- Francis Galton (1907), Vox populi, *Nature* 75, 450-451.
- scikit-learn, [Permutation importance with correlated features](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html).
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., section 8.2 (free online).

## Navigation

← Previous: [M08-07 Decision trees](../07-decision-trees/) · ↑ [M08 Supervised Learning](../) · Next: [M08-09 Gradient boosting](../09-gradient-boosting-xgboost-lightgbm/) →
