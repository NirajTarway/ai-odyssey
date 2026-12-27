# Decision Trees

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 7 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/07-decision-trees/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/07-decision-trees/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/07-decision-trees/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/07-decision-trees/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • measure how mixed a group is, with **Gini impurity** and **entropy**<br>• find the best question by trying them all<br>• build a tree **from scratch** that agrees with scikit-learn<br>• read a tree and explain a single prediction<br>• control its size with depth, leaf size and **pruning**<br>• predict numbers with a **regression tree**<br>• recognise the weak spots: instability, diagonals, extrapolation |
| **Before you start** | [M01-19 Entropy](../../../01-math/01-statistics/19-entropy-cross-entropy-kl/), [M07-04 Overfitting and underfitting](../../07-ml-foundations/04-overfitting-underfitting-bias-variance/), [M07-07 Cross-validation](../../07-ml-foundations/07-cross-validation/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | Titanic passengers (891) and California Housing (20,640 districts). Without internet, simulated stand-ins, and the notebooks say so |

## The picture

![A decision tree for Titanic passengers. The first question is the sex, then class for women and age for men; the boxes at the bottom are blue where most survived and orange where most died.](images/a-tree-to-read.png)

*The whole model in one picture. Start at the top, go left for yes and right for no, and read the answer at the bottom.*

## Why it matters

A decision tree is a model you can print and hand to someone who has never heard of machine learning. It asks a few yes/no questions and gives an answer. Doctors, banks and call centres have used such charts for a long time; here the computer finds the questions in the data. A single tree is rarely the most accurate model. But random forests and gradient boosting, among the strongest methods for tables of data, are made of nothing else.

## Intuition

You're playing Twenty Questions. "Is it alive?" is a good first question because it splits the possibilities well. "Is it my neighbour's cat?" is a bad one: usually the answer is no, and you've learned almost nothing. A decision tree plays the same game. At each step it tries every question it could ask, takes the one that sorts the cases best, and then repeats the game in each of the two groups.

It never thinks ahead. That makes it fast, and sometimes a little short-sighted.

## Definition and formula

For a group in which a share $p$ belongs to class 1:

$$\text{Gini} = 2p(1-p) \qquad\qquad \text{entropy} = -p\log_2 p - (1-p)\log_2(1-p)$$

A question splits $n$ cases into $n_{\text{yes}}$ and $n_{\text{no}}$. Its value is the drop in impurity:

$$\text{gain} = \text{impurity(parent)} - \left(\frac{n_{\text{yes}}}{n}\,\text{impurity(yes)} + \frac{n_{\text{no}}}{n}\,\text{impurity(no)}\right)$$

| Word | Meaning |
|---|---|
| **impurity** | 0 when all cases belong to one class, largest for an even mix |
| **leaf** | a group that isn't split any further; it predicts its majority class, or its mean for numbers |
| **depth** | the largest number of questions in a row |
| **pruning** | cutting back branches that aren't worth their size: minimise impurity + $\alpha$ × number of leaves |

A regression tree uses the squared error around the group's mean instead of the impurity.

## Results from the lesson

| Topic | Finding |
|---|---|
| the first question | sex: a gain of 0.145, against 0.059 for class and 0.049 for fare |
| no size limit | 98% right on the training passengers, 79% on new ones, no better than the single question "a man?" |
| the best depth | 3 (0.818 in cross-validation); depth 2 is *worse* than depth 1 |
| house prices from the location | test RMSE 0.65 (in $100,000) with depth 10; a flat plane 0.99 |
| scaling | the logarithm of the fare and the age in days give exactly the same predictions |
| instability | 100 trees on resampled data agree on only 25% of the passengers |
| voting | a single tree gets 0.772 on average, the majority vote of all 100 gets 0.839 |
| feature importance | in a full tree, a random lottery number looks more important than the class |

![Three maps of California cut into rectangles coloured by predicted house price: 4 rectangles at depth 2, 32 at depth 5, 763 at depth 10, where the expensive coast stands out.](images/california-in-rectangles.png)

*A regression tree that only knows longitude and latitude. Each rectangle predicts the average price of its districts, and with more questions the expensive coast appears by itself.*

## The playground

| Section | What you do |
|---|---|
| Find the best question | slide an age threshold and watch the impurity (works without a kernel) |
| Grow the tree | add a level at a time: the tree and its rectangles grow together (works without a kernel) |
| Follow a passenger | describe a passenger and see how each answer changes their chance |
| California as a staircase | rotate a 3D map of house prices while the tree gets deeper (works without a kernel) |
| Shake the data | draw new samples: which questions survive? |
| **Watch it grow, live** | press ▶: the tree asks its next best question, and is tested after each one |
| Quiz: questions about questions | seven questions |

## Exercises

1. Two questions with the same number of mistakes: why a tree prefers one of them.
2. Rewrite a tree as a Python function a colleague could read.
3. Find the second question for men and for women with your own search.
4. The simplest tree that's good enough: the one-standard-error rule.
5. Teach a tree about growth, by letting it correct a straight line.
6. Challenge: beat the lesson's 8-leaf tree with 4 leaves and better features.

## Choosing at a glance

| If... | Then |
|---|---|
| people have to follow the decision step by step | a small tree: depth 3 or 4, or pruned |
| only accuracy counts | many trees: a random forest or gradient boosting |
| the features have wildly different units, or outliers | a tree doesn't mind |
| the target grows beyond what you've seen | model the trend separately; a tree can't extrapolate |
| the boundary is slanted | add the difference or ratio as a feature |
| you need stable explanations | check several resampled trees first |

<details>
<summary><b>Deep dive: Gini, entropy, and why not simply count mistakes?</b></summary>

Take 400 cases of each class and two questions. Question A gives groups of [300, 100] and [100, 300]. Question B gives [200, 400] and [200, 0]. A majority vote makes 200 mistakes either way. But B has produced a finished, pure group, and that's worth something: the next questions can concentrate on the rest.

The reason lies in the shape of the curves. The share of mistakes, $\min(p, 1-p)$, consists of two straight pieces. If both groups after a split have the same majority as before, the average doesn't move at all, so the tree sees no gain and stops, even though the groups have become purer. Gini and entropy are **curved** (concave): whenever the two groups have different shares, the average impurity strictly falls. Small steps in the right direction get rewarded.

With $K$ classes the formulas become

$$\text{Gini} = 1 - \sum_{k=1}^{K} p_k^2 \qquad\qquad \text{entropy} = -\sum_{k=1}^{K} p_k \log_2 p_k$$

The gain in entropy has a name of its own, **information gain**. It equals the mutual information between the answer to the question and the class (M01-19): how many bits the answer tells you about the outcome.

Finding the best *whole* tree, rather than the best next question, is an NP-hard problem. That's why practical methods are greedy.

</details>

## Summary

- A decision tree asks yes/no questions about one feature at a time and predicts the majority (or the mean) of the leaf a case ends up in.
- It picks each question greedily, by the largest drop in Gini impurity, entropy or squared error.
- Without limits it memorises. Use depth, leaf size or pruning, chosen by cross-validation.
- It needs no scaling, finds combinations of features by itself, and explains each prediction in a few steps.
- It's unstable, draws only rectangles and can't extrapolate. A vote of many trees fixes the first problem.

## Data and citation

- Titanic passenger data from [seaborn-data](https://github.com/mwaskom/seaborn-data).
- Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291-297. California Housing, via scikit-learn.

## Further reading

- Leo Breiman, Jerome Friedman, Richard Olshen and Charles Stone (1984), *Classification and Regression Trees*, Wadsworth.
- J. Ross Quinlan (1986), Induction of decision trees, *Machine Learning* 1, 81-106.
- Laurent Hyafil and Ronald Rivest (1976), Constructing optimal binary decision trees is NP-complete, *Information Processing Letters* 5(1), 15-17.
- scikit-learn, [Decision Trees](https://scikit-learn.org/stable/modules/tree.html).
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., section 8.1 (free online).

## Navigation

← Previous: [M08-06 Support Vector Machines](../06-support-vector-machines/) · ↑ [M08 Supervised Learning](../) · Next: [M08-08 Bagging and random forests](../08-bagging-random-forests/) →
