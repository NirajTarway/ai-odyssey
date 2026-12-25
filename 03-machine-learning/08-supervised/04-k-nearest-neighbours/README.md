# k-Nearest Neighbours

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 4 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/04-k-nearest-neighbours/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/04-k-nearest-neighbours/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/04-k-nearest-neighbours/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/04-k-nearest-neighbours/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • predict by the vote (or average) of the **k nearest** training rows, written **from scratch**<br>• explain why **scaling** decides what "near" means<br>• **choose k** by cross-validation and read the bias-variance trade-off in the decision regions<br>• use other **distances** and **distance-weighted** votes<br>• apply kNN to **regression**, and know that it can't extrapolate<br>• recognise the **curse of dimensionality** and protect kNN from useless features |
| **Before you start** | [M07-02 The ML workflow](../../07-ml-foundations/02-ml-workflow-scikit-learn/), [M07-04 Bias and variance](../../07-ml-foundations/04-overfitting-underfitting-bias-variance/), [M07-07 Cross-validation](../../07-ml-foundations/07-cross-validation/); distances in [M02-02](../../../01-math/02-linear-algebra/02-dot-product-norms-angles/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the Palmer penguins (342 penguins with measurements, 3 species; Gorman, Williams and Fraser, 2014) via seaborn. Without internet, a simulated stand-in with the same columns, and the notebooks say so |

## The picture

![Three maps of penguin species by bill length and depth: jagged borders for k = 1, smoother ones for k = 7, and very smooth ones for k = 101.](images/choosing-k.png)

*How many neighbours should vote? One follows every odd penguin, 101 miss the detail, 7 does well.*

## Why it matters

kNN is the simplest learner there is: no training, no weights, just "find the most similar cases and copy their answer". It's a strong non-linear baseline when there are few features on comparable scales, and the same idea of similarity is behind recommendation systems, search by example and the embeddings of Part 5. Its weak points teach the most: the answer depends entirely on how distance is measured, and in many dimensions distance stops meaning much.

## Intuition

Picture every training penguin as a point in a space with one axis per measurement. A new penguin lands somewhere in that space; draw the smallest circle around it that holds $k$ training penguins and let them vote. A small circle follows every local quirk, including the odd penguin that looks like another species (variance). A huge circle reaches into other clusters, so the biggest species wins (bias). The circle is only round if the axes are on comparable scales: if one axis is in grams and another in millimetres, the "circle" is a thin sliver along the grams axis. And when the space has hundreds of axes, every point is about equally far from every other, so the circle holding the $k$ nearest is barely smaller than the whole space.

## Results from the lesson

| Topic | Finding |
|---|---|
| kNN from scratch | 15 lines; the same predictions as `KNeighborsClassifier` for k = 1, 5 and 15 |
| scaling | on raw features body mass makes up 99.96% of the distance; test accuracy 0.860 raw vs 0.988 standardised (k = 5) |
| choosing k (bill length and depth) | CV accuracy 0.949 at k = 1, best 0.973 at k = 7, 0.797 at k = 151; at k = 151 only 1 training penguin is still predicted Chinstrap |
| distances and weights | small differences; distance weights help at large k (0.973 instead of 0.945 at k = 51) |
| kNN regression (body mass from flipper length) | test RMSE 549 g (k = 1), 400 g (k = 15), 532 g (k = 150), linear regression 393 g; flat at 5,607 g beyond the longest flipper |
| neighbourhoods in many dimensions | the cube holding 1% of the data spans 63% of each axis in 10 dimensions, 95% in 100 |
| distance concentration | farthest / nearest − 1: 616 in 1 dimension, 0.11 in 1,000 |
| noise features | CV accuracy 0.988 with the 4 real features, 0.922 with 10 noise columns added, 0.746 with 100 |

## The playground

| Section | What you do |
|---|---|
| The k slider | slide k from 1 to 151 and watch the decision regions and the training, CV and test accuracy (works without a kernel) |
| Place a penguin | move a new penguin with sliders, change k, switch scaling off, and see its neighbours and their vote |
| Scaling on and off | switch between raw and standardised bill length and body mass: 0.884 vs 0.942 test accuracy (works without a kernel) |
| Distances in many dimensions | slide from 1 to 1,000 dimensions and watch the distance histogram collapse around its average (works without a kernel) |
| Quiz: neighbours | seven questions on scaling, k, noise, ties and extrapolation |

## Exercises

1. The nearest neighbours of one penguin: Euclidean and Manhattan distances share only 3 of the 5 neighbours, and the vote flips.
2. Three rulers: CV accuracy 0.762 raw, 0.988 standardised or min-max scaled.
3. Choose k for male vs female: k = 5 (CV 0.916) against 0.867 for k = 1.
4. kNN regression for body mass from three measurements: CV RMSE 327 g (k = 19) against 400 g for linear regression.
5. Noise and how to remove it: 50 noise columns cut the accuracy to 0.809; `SelectKBest` inside the pipeline restores 0.988.
6. Challenge: species columns and a grid over k, weights and distance reach a CV accuracy of 0.932 for the penguins' sex.

## Choosing at a glance

| If... | Then |
|---|---|
| a few meaningful, numeric features | kNN is a good non-linear baseline |
| features on different scales | `StandardScaler` (or `MinMaxScaler`) in a pipeline, always |
| choosing k | cross-validation over odd values; a flat region means any k there is fine |
| large k needed, or unequal class sizes | `weights="distance"` |
| many features, some useless | select features or reduce dimensions first (M06-05, M06-06) |
| very large training sets | tree-based or approximate neighbour search, or another model |
| you need predictions outside the training range | not kNN: it can't extrapolate |

<details>
<summary><b>Deep dive: how good can a nearest-neighbour rule be?</b></summary>

Cover and Hart (1967) proved a striking result: as the training set grows, the error rate of the **1-nearest-neighbour** rule is at most **twice** the lowest error any classifier could achieve (the Bayes error, the error of a rule that knows the true class probabilities). With $k$ growing too, but slower than $n$ ($k \to \infty$, $k/n \to 0$), kNN's error approaches the Bayes error itself: kNN is **consistent**, it can learn any boundary given enough data.

The catch is "given enough data". The number of points needed to keep neighbours close grows exponentially with the number of dimensions: to keep the nearest neighbour within a fixed distance, you need about $c^d$ points for some constant $c > 1$. That's the formal side of the curse of dimensionality. Beyer et al. (1999) showed that, under broad conditions, the ratio of the farthest to the nearest distance tends to 1 as the dimension grows, which is the concentration seen in the lesson.

kNN still works well on real high-dimensional data when the points lie near a low-dimensional structure (images of digits, word embeddings) and the distance is chosen to respect it. That's why modern similarity search pairs neighbours with learned embeddings.

</details>

## Summary

- kNN predicts from the $k$ most similar training rows: a majority vote for classes, an average for numbers. Fitting only stores the data.
- Distances depend on units: scale the features, or one of them decides everything.
- Small $k$ means variance (ragged regions), large $k$ means bias (small classes are outvoted); cross-validation chooses $k$.
- kNN regression is a step function and can't extrapolate.
- In many dimensions, and with useless features, nearest neighbours stop being near: select features before using kNN.

## Data and citation

- Gorman, K. B., Williams, T. D., & Fraser, W. R. (2014). Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus *Pygoscelis*). *PLoS ONE*, 9(3), e90081. Data via the [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) package (Horst, Hill & Gorman, 2020), CC0.

## Further reading

- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., sections 2.2 and 4.7 (free online).
- Thomas Cover and Peter Hart (1967), Nearest neighbor pattern classification, *IEEE Transactions on Information Theory* 13(1), 21-27.
- scikit-learn, [Nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html).

## Navigation

← Previous: [M08-03 Logistic regression](../03-logistic-regression/) · ↑ [M08 Supervised Learning](../) · Next: [M08-05 Naive Bayes](../05-naive-bayes/) →
