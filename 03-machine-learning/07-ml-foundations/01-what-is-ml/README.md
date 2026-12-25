# What is machine learning?

*M07 ML Foundations · Part 3: Machine Learning · Lesson 1 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/01-what-is-ml/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/01-what-is-ml/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/01-what-is-ml/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/07-ml-foundations/01-what-is-ml/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell **learning from data** apart from hand-written rules<br>• use the vocabulary: **features, labels, model, training, prediction, parameters, hyperparameters**<br>• recognise **supervised** (regression, classification), **unsupervised** and **reinforcement** learning<br>• train a first classifier, regression and clustering in scikit-learn with `fit` and `predict` |
| **Before you start** | [M00-05 pandas essentials](../../../00-foundations/00-python/05-pandas-essentials/), [M02-06 least squares](../../../01-math/02-linear-algebra/06-linear-systems-least-squares/) and [M06-04 scaling and data leakage](../../../02-data-science/06-feature-engineering/04-scaling-and-data-leakage/) |
| **Time** | about 60 minutes for the lesson, 45 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Iris](https://doi.org/10.24432/C56C76) (150 flowers, bundled with scikit-learn), California Housing (20,640 districts, downloaded by scikit-learn) and [Wholesale customers](https://doi.org/10.24432/C5030X) (440 businesses, a small UCI download); offline, simulated stand-ins |

## The picture

![Scatter plot of iris petals with two hand-drawn cuts that separate setosa, versicolor and virginica, with a few flowers on the wrong side.](images/rules-by-hand.png)

*Two rules drawn by eye already sort most of the flowers. Machine learning finds such rules by itself.*

## Why it matters

Everything in the rest of this course, from decision trees to large language models, is machine learning. The same few ideas appear every time: examples with features and labels, a model with blanks that training fills in, settings you choose yourself, and a test on examples the model hasn't seen. Getting the words and the three kinds of learning straight now makes every later lesson easier.

## Intuition

Normally a person writes the rules and the computer applies them. In machine learning, a person chooses a **family of rules with blanks** (a model) and supplies **examples**; the computer fills in the blanks so that the rule fits the examples, then applies the finished rule to new cases. With answers attached to the examples, that's **supervised** learning; without answers, the computer can only look for structure (**unsupervised**); with only rewards for its actions, it learns by trial and error (**reinforcement**).

## Results from the lesson

| Topic | Finding |
|---|---|
| hand-made rule vs learned | iris: a rule written by eye (petal length < 2.5, petal width < 1.75) gets 96%; a depth-2 decision tree learns almost the same rule (petal width ≤ 0.80, ≤ 1.75) and also gets 96% |
| a learner from scratch | trying every cut point on petal width finds 1.65 cm, right for 94% of versicolor and virginica |
| hyperparameter vs parameters | tree depth 1: 67% on new flowers; depth 2: 96%; depth 4+: 100% of training flowers, 98% of new ones |
| regression | house value = 0.451 + 0.418 × income (in units of \$100,000 and \$10,000), the same from NumPy least squares and scikit-learn; R² = 0.47 |
| clustering | k-means with k = 2 on log spending: one group buys fresh and frozen food, the other groceries, milk and detergents; it matches the hidden channel (hotel/restaurant/café or shop) for 86% of customers |
| reinforcement | a slot-machine agent that explores 10% of the time raises its reward from 0.47 (random) to about 0.63 (best possible 0.65) |

## The playground

| Section | What you do |
|---|---|
| Be the learner | set two cut points by hand and try to beat the decision tree |
| Watch a tree grow | slide the tree's depth: its rule, its areas and its accuracy (works without a kernel) |
| What if one house is strange? | place a 41st district anywhere and watch the learned line move |
| Customers in 3D | rotate the customers, coloured by 2, 3 or 4 clusters or by their real channel (works without a kernel) |
| k-means, step by step | a from-scratch k-means, animated from bad starting centres (works without a kernel) |
| Explore or exploit? | change how often the agent experiments and see what it earns |
| Quiz | ten problems: regression, classification, clustering or reinforcement? |

## Exercises

1. Split the iris table into features `X` and labels `y`, and count examples, features and classes.
2. Write the simplest learner from scratch and find the best single measurement.
3. Fit a line, read its parameters, and sort six settings into parameters and hyperparameters.
4. Name the kind of ML for six problems.
5. Cluster the customers raw and prepared: does preparation matter without labels?
6. Challenge: write a hand-made rule for the wine cultivars with at most two measurements, and compare it with a learned tree.

## Definitions

- **Features** `X`: the inputs, one column per measurement. **Label** `y`: the answer to predict.
- **Model**: a family of possible rules, such as "all straight lines" or "all decision trees with at most two questions".
- **Training** (`fit`): choosing the rule in the family that best fits the examples, by setting its **parameters** (slope and intercept, cut points, cluster centres).
- **Hyperparameters**: settings chosen before training (`max_depth`, `n_clusters`), which define the family or the search.
- **Prediction** (`predict`): applying the trained rule to new examples.
- **Supervised learning**: examples come with labels. **Classification** predicts a category, **regression** a number.
- **Unsupervised learning**: no labels; find structure such as clusters.
- **Reinforcement learning**: an agent learns which actions bring rewards, by trial and error.

<details>
<summary><b>Deep dive: training is optimisation</b></summary>

Write the model as a function f(x; θ) of the features x and the parameters θ (theta: the blanks). For the house-price line, θ = (intercept, slope) and f(x; θ) = intercept + slope × x. Training chooses θ to make a **loss** small: a number that measures how badly the model fits the training examples. Least squares uses the mean squared error, (1/n) Σ (yᵢ − f(xᵢ; θ))², and for a straight line the best θ has an exact formula (M02-06). Most models have no such formula, so the loss is minimised step by step, for example by gradient descent (M03-07, M03-08): that's how neural networks with millions of parameters are trained. A decision tree uses a greedy search instead: at each step it tries every feature and cut point and keeps the one that most reduces its loss (exercise 2 is the one-step version). Hyperparameters sit outside this loop: they choose the family f and the search, and are compared by testing the trained models on held-out data (M07-03, M07-08). Unsupervised methods also minimise a loss (k-means minimises the total squared distance from each point to its centre), but one that uses no labels. Reinforcement learning maximises the total reward the agent collects over time.

</details>

## Summary

- Machine learning finds rules from **examples**; a person chooses the model, the data and the settings.
- `X` holds the features, `y` the labels; training sets the **parameters**; **hyperparameters** are set before training.
- **Supervised**: classification (categories) or regression (numbers). **Unsupervised**: structure without labels. **Reinforcement**: actions and rewards.
- In scikit-learn: create a model, `fit`, `predict`. Judge it on examples it didn't learn from.

## Data and citation

- Fisher, R. A. (1936). [Iris](https://doi.org/10.24432/C56C76) [Dataset]. UCI Machine Learning Repository, CC BY 4.0; bundled with scikit-learn as `load_iris`.
- Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291-297. The California Housing data, from the 1990 US census, via scikit-learn's `fetch_california_housing`.
- Cardoso, M. (2013). [Wholesale customers](https://doi.org/10.24432/C5030X) [Dataset]. UCI Machine Learning Repository, CC BY 4.0.

## Further reading

- scikit-learn, [An introduction to machine learning with scikit-learn](https://scikit-learn.org/stable/tutorial/basic/tutorial.html): the vocabulary and the `fit`/`predict` pattern.
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani, [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free PDF), chapter 2, "Statistical learning".
- Google, [Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course): short free modules with interactive exercises.
- Richard S. Sutton and Andrew G. Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) (free online), chapter 2 on the slot-machine ("multi-armed bandit") problem.

## Navigation

← Previous: [Part 2 capstone](../../../02-data-science/capstone/) · ↑ [M07 ML Foundations](../) · Next: [M07-02 The ML workflow and the scikit-learn API](../02-ml-workflow-scikit-learn/) →
