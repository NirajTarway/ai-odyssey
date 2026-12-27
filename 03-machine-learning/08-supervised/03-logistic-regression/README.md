# Logistic regression

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 3 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/03-logistic-regression/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/03-logistic-regression/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/03-logistic-regression/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/03-logistic-regression/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • explain why a straight line is the wrong model for a yes/no target<br>• use the **sigmoid** and the **log-odds**, and read weights as **odds ratios**<br>• define the **log loss** and see why it replaces the squared error<br>• train logistic regression with **gradient descent from scratch**, and match scikit-learn<br>• draw and move the **decision boundary**<br>• see why the weights need a **penalty** when classes separate perfectly<br>• extend the model to several classes with the **softmax** |
| **Before you start** | [M08-01 Linear regression](../01-linear-regression/), [M07-06 Classification metrics](../../07-ml-foundations/06-classification-metrics/); the maths in [M01-21 Maximum likelihood](../../../01-math/01-statistics/21-estimation-mle/) and [M01-19 Cross-entropy](../../../01-math/01-statistics/19-entropy-cross-entropy-kl/) |
| **Time** | about 70 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the Titanic passenger list (891 passengers; seaborn's copy), with a simulated stand-in offline, and the notebooks say so; the Iris flowers (150 flowers, 3 species; Fisher, 1936), bundled with scikit-learn |

## The picture

![Map of the predicted chance of survival on the Titanic by age and fare: straight bands from red to blue, with the 50% line in the middle.](images/straight-boundaries.png)

*Logistic regression turns two numbers into a probability. The colours change smoothly, but every boundary is a straight line.*

## Why it matters

Many questions have a yes-or-no answer: will this passenger survive, is this email spam, will this customer leave? Logistic regression is the first model to try. It predicts a probability, its weights read as changes in the odds, it trains in a fraction of a second, and it's the baseline every other classifier is measured against. It's also one neuron of a neural network: a weighted sum followed by a sigmoid, trained by gradient descent on the cross-entropy. Everything here returns in Part 4.

## Intuition

Start from a linear score, as in linear regression, but don't read it as the answer. Read it as the **log-odds** of a yes, a number from −∞ to +∞, and squeeze it into a probability with the S-shaped sigmoid. Training looks for the weights under which the outcomes we saw were most likely (maximum likelihood), which is the same as minimising the log loss: a bowl with one lowest point, so gradient descent finds it. Where the score is 0 the probability is 0.5, and that's the decision boundary: a straight line, plane or hyperplane. Make all the weights larger and the boundary stays put while the model gets more confident. That's why, when classes separate perfectly, the weights run off to infinity unless a penalty holds them back.

## Results from the lesson

| Topic | Finding |
|---|---|
| a straight line for 0/1 | linear regression predicts from −0.28 to 1.10; 18 of 223 test passengers fall outside [0, 1] |
| one feature, sex | intercept 1.093 = log-odds for women (75% survived); weight −2.577 = log of the odds ratio 0.076; the model reproduces the table exactly |
| log loss vs squared error | over the weight of sex, the log loss is a bowl; the squared error flattens out |
| gradient descent from scratch | same weights as scikit-learn within 4 × 10⁻⁷; learning rates up to 4 converge (rate 4 in 72 steps), 8 doesn't; the safe bound is 3.96 |
| six features | odds ratios: man 0.06, each class step down 0.39, each year of age 0.956 (ten years 0.64), each sibling or spouse 0.62 |
| scores | test accuracy 0.776 (always "died": 0.614); log loss 0.475 (constant rate: 0.667); CV accuracy 0.798 |
| decision boundary | age and fare only: a straight line, test accuracy 0.63 |
| perfect separation | setosa vs the rest without a penalty: the weights grow from 2.1 to 17.3 over 100,000 steps while the loss goes to 0; C = 1 keeps them at about 2.5 |
| softmax on Iris petals | gradient descent matches scikit-learn within 10⁻⁷; 44 of 45 test flowers correct |

## The playground

| Section | What you do |
|---|---|
| The sigmoid surface in 3D | rotate the probability surface over age and fare while a slider runs gradient descent (works without a kernel) |
| Move the boundary yourself | set the intercept and two weights; see the boundary, each passenger on your sigmoid, and your log loss against the best |
| Threshold explorer | slide the threshold over the predicted probabilities of survivors and victims; accuracy, recall and precision update (works without a kernel) |
| Softmax regions | slide the penalty C and watch the Iris regions and their confidence (works without a kernel) |
| **Train it live** | press ▶ and watch the border between survivors and victims turn into place |
| Quiz: read the model | seven questions on log-odds, odds ratios, boundaries, penalties and the softmax |

## Exercises

1. Odds and log-odds by hand: the weight of sex is the log of the odds ratio 0.076.
2. Log loss by hand: 0.475; 11 test passengers with a loss above 2, the worst a woman in first class given 0.95 who died.
3. Gradient descent with the L2 penalty reproduces scikit-learn's default model; the weights shrink from 1.78 to 1.51 at C = 0.1.
4. Where is the boundary? Boundary fares of £23, £36 and £69 at ages 10, 30 and 60; a 30-year-old man in third class would need £3,100.
5. The softmax by hand: it matches `predict_proba`, reduces to a sigmoid for two classes and ignores a common shift.
6. Challenge: 16 engineered features (children, family size, interactions) raise the CV accuracy from 0.799 to 0.828 with the same linear model.

## Choosing at a glance

| If... | Then |
|---|---|
| you need a first classifier | logistic regression in a pipeline with `StandardScaler` |
| you need probabilities | `predict_proba`, judged by log loss or calibration, not just accuracy |
| you want to explain the model | odds ratios, `np.exp(coef_)`, on the original units |
| the classes separate (almost) perfectly | keep the default L2 penalty; tune `C` (or `alpha` in scikit-learn 1.10+) |
| you have many features and want fewer | an L1 penalty |
| there are more than two classes | the same code: the softmax is used automatically |
| the boundary should curve | add features (squares, interactions) or use a non-linear model |

<details>
<summary><b>Deep dive: why the gradient is so simple, and what "C" really is</b></summary>

For one example with score $z = w^\top x$ and $p = \sigma(z)$, the loss is $\ell = -[y \log p + (1-y)\log(1-p)]$. The sigmoid's derivative is $\sigma'(z) = p(1-p)$, so $\frac{\partial \ell}{\partial z} = -\frac{y}{p}p(1-p) + \frac{1-y}{1-p}p(1-p) = p - y$, and $\frac{\partial \ell}{\partial w} = (p - y)x$. Averaging gives $\frac{1}{n}A^\top(p - y)$: the same form as linear regression's gradient, because both are generalised linear models with their "natural" link function.

The second derivative is $\frac{1}{n}A^\top \text{diag}(p(1-p)) A$, positive semi-definite, so the loss is convex. Since $p(1-p) \le \frac{1}{4}$, the curvature is at most a quarter of $\frac{1}{n}A^\top A$, which gives the safe learning rate of the lesson. Newton's method uses this matrix directly (iteratively reweighted least squares); scikit-learn's L-BFGS approximates it.

scikit-learn's penalised objective is $C\sum_i \ell_i + \frac{1}{2}\lVert w \rVert^2$. Dividing by $Cn$ gives the mean log loss plus $\frac{1}{2Cn}\lVert w \rVert^2$, the form used in the exercises. So `C` is an inverse penalty strength **per training row**: with more data, the same `C` matters less. scikit-learn 1.10 calls the strength `alpha = 1 / C` directly; the lesson's `logistic(C)` helper translates between the two.

</details>

## Summary

- Logistic regression models the log-odds as a linear function of the features; the sigmoid turns it into a probability.
- It minimises the log loss (maximum likelihood), a convex bowl; the gradient $\frac{1}{n}A^\top(p - y)$ makes gradient descent from scratch a few lines.
- $e^{b_j}$ is an odds ratio: a man's odds of surviving the Titanic were 0.06 times a woman's; each class step down multiplied them by 0.39.
- The decision boundary is straight; scaling all the weights changes the confidence, not the boundary.
- With separable classes, unpenalised weights grow without limit; the default L2 penalty (`C`, or `alpha = 1/C`) keeps them finite.
- The softmax handles several classes: on the Iris petals, 44 of 45 test flowers correct.

## Data and citation

- Titanic passenger list: seaborn's copy (`seaborn-data/titanic.csv`) of the widely used teaching dataset, originally compiled from passenger records such as [Encyclopedia Titanica](https://www.encyclopedia-titanica.org/).
- R. A. Fisher (1936), The use of multiple measurements in taxonomic problems, *Annals of Eugenics* 7(2), 179-188. Distributed with scikit-learn ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris), CC BY 4.0).

## Further reading

- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., chapter 4 (free online).
- D. R. Cox (1958), The regression analysis of binary sequences, *Journal of the Royal Statistical Society, Series B* 20(2), 215-242.
- scikit-learn, [Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression).

## Navigation

← Previous: [M08-02 Ridge, Lasso and Elastic Net](../02-ridge-lasso-elastic-net/) · ↑ [M08 Supervised Learning](../) · Next: [M08-04 k-nearest neighbours](../04-k-nearest-neighbours/) →
