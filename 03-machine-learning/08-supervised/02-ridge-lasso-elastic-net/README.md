# Ridge, Lasso and Elastic Net

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 2 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/02-ridge-lasso-elastic-net/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see why least squares fails with few rows or correlated features (high **variance**)<br>• fit **ridge** (L2 penalty), from its formula and with scikit-learn<br>• fit the **lasso** (L1 penalty) with coordinate descent, and see why it sets coefficients to exactly zero<br>• mix both with **Elastic Net**<br>• choose α by **cross-validation** with `RidgeCV`, `LassoCV` and `ElasticNetCV`<br>• avoid the two classic traps: unscaled features and over-reading which features the lasso keeps |
| **Before you start** | [M08-01 Linear regression](../01-linear-regression/); [M07-04 Bias and variance](../../07-ml-foundations/04-overfitting-underfitting-bias-variance/) and [M07-07 Cross-validation](../../07-ml-foundations/07-cross-validation/); the lasso for feature selection was previewed in [M06-05](../../../02-data-science/06-feature-engineering/05-feature-selection/) |
| **Time** | about 70 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | the [Ames Housing data](https://www.openml.org/d/43926) (De Cock, 2011): 2,930 houses sold in Ames, Iowa, 2006 to 2010; its 34 number columns predict the log sale price, with only **150 training houses**. Without internet, a simulated stand-in with the same columns, and the notebooks say so |

## The picture

![Two diagrams of coefficients. The ridge's circular budget is touched away from the axes; the lasso's diamond is touched at a corner, where one coefficient is exactly 0.](images/why-lasso-gives-zeros.png)

*Why does the lasso drop features when ridge doesn't? A diamond has corners, and the solution likes to sit on one.*

## Why it matters

Real data often has many features, some nearly duplicates of each other, and not enough rows to pin down every coefficient. Least squares then fits the noise: coefficients swing wildly and test scores depend on luck. A penalty on the size of the coefficients trades a little bias for a big drop in variance. Ridge, Lasso and Elastic Net are the standard ways to do this, they're a line of scikit-learn each, and the same idea (weight decay, L1 and L2 penalties) runs through logistic regression, neural networks and boosting.

## Intuition

Least squares looks for the lowest point of a bowl. Ridge adds a second bowl centred at zero, so the lowest point of the sum is pulled towards zero: every coefficient shrinks a little, and correlated features end up sharing the weight. The lasso adds a pyramid instead of a bowl. The pyramid has sharp edges along the axes, so the lowest point often lies exactly on one of them, and those coefficients are exactly zero. Seen as a constraint, ridge keeps the coefficients inside a circle and the lasso inside a diamond, and the diamond's corners are where features drop out. α sets how strong the pull is, and cross-validation chooses it.

## Results from the lesson

| Topic | Finding |
|---|---|
| least squares on 150 houses | training R² 0.890, test 0.761; garage spaces −0.006 next to garage area +0.050; living area is the exact sum of the three floor areas |
| luck of the sample | over 40 random training sets, test R² from 0.07 to 0.78 (mean 0.694) |
| ridge | the formula matches scikit-learn to 10⁻¹⁶; α = 50: training 0.873, test 0.798; both garage coefficients positive (+0.029, +0.040) |
| lasso | coordinate descent by hand within 5 × 10⁻⁵ of scikit-learn; α = 0.0126 keeps 20 of 34 features, test 0.782; the last to drop out: basement area, living area, year built, garage spaces; nothing is left from α ≈ 0.4 |
| geometry, two features | ridge α = 400 gives (0.077, 0.065); the lasso α = 0.25 gives (0.064, 0): garage area exactly 0 |
| Elastic Net | l1_ratio 1, 0.5 and 0.1 keep 20, 21 and 24 features (test 0.782, 0.785, 0.794) |
| cross-validation | `RidgeCV` α = 50 (0.798), `LassoCV` α = 0.0126 (0.782, 20 features); `ElasticNetCV` prefers the pure lasso |
| 40 training sets | mean ± sd: least squares 0.694 ± 0.146, ridge 0.771 ± 0.028, lasso 0.769 ± 0.036; each beats least squares on 39 of 40 |
| training size | the gain from ridge: +0.225 with 60 houses, practically 0 with 2,000 |
| scaling | ridge without standardising: test 0.757 instead of 0.798 |
| lasso stability | over bootstrap samples, 4 features are always kept, 22 are kept in between 20% and 80% of the fits |

## The playground

| Section | What you do |
|---|---|
| The alpha slider | slide α for ridge or the lasso and watch the 34 coefficients and the training and test R² (works without a kernel) |
| Circle and diamond | grow the L2 circle and the L1 diamond and see where they first touch the loss contours (works without a kernel) |
| The penalised loss in 3D | rotate the loss surface with no penalty, L2 and L1 penalties, and watch its lowest point move (works without a kernel) |
| Training-size lab | 40 to 2,400 training houses, 15 samples each: least squares vs ridge (works without a kernel) |
| **The lasso at work, live** | press ▶: one weight after the other is updated, and most of them stay at zero |
| Quiz: which penalty? | seven situations: ridge, lasso, Elastic Net, scaling and tuning |

## Exercises

1. Ridge by hand: the formula matches `Ridge`; the coefficient vector shrinks from length 0.263 (α = 0.01) to 0.077 (α = 1,000).
2. How few features does the lasso need? 22, 15, 8, 6 and 4 features from α = 0.01 to 0.2; the six at α = 0.1 are size, age and garage.
3. Choose α by cross-validation by hand: α ≈ 56 like `RidgeCV`, whose CV score (0.813 vs 0.808) is slightly optimistic because the scaler saw all the folds.
4. The penalty depends on the units: lot area in acres changes the unscaled model (a lot effect of 0.060 vs 0.0065 per acre) but not the standardised one.
5. Effective degrees of freedom: ridge at α ≈ 56 uses about 20 of the 33 available.
6. Challenge: 629 squares and products on 150 houses: least squares −3.0, ridge −2.2, the lasso 0.761 with 47 terms.

## Choosing at a glance

| If... | Then |
|---|---|
| prediction is the goal, features are many or correlated | ridge, α by `RidgeCV` |
| you expect only a few features to matter, or want a short model | the lasso, α by `LassoCV` |
| groups of correlated features, and you still want some dropped | Elastic Net, `ElasticNetCV` over a few `l1_ratio` values |
| any of these | `StandardScaler` first, inside a pipeline |
| you have many more rows than features | the penalty may not matter; compare with plain least squares |
| you want to say which features matter | check how stable the lasso's choice is over bootstrap samples |

<details>
<summary><b>Deep dive: shrinkage through the singular values</b></summary>

Write the standardised features as $Z = U D V^\top$ (the singular value decomposition, M02-08). Least squares predicts $\hat y = \sum_j u_j u_j^\top y$: it keeps every direction $u_j$ of the data in full. Ridge predicts $\hat y = \sum_j \frac{d_j^2}{d_j^2 + \alpha} u_j u_j^\top y$: each direction is kept in proportion $d_j^2 / (d_j^2 + \alpha)$. Directions with lots of variation in the features (large $d_j$) are barely touched; directions with little variation (small $d_j$, the near-duplicates of correlated features) are shrunk away. That's why ridge stabilises exactly what least squares gets wrong.

Summing those factors gives the **effective degrees of freedom**, $\text{df}(\alpha) = \sum_j \frac{d_j^2}{d_j^2 + \alpha}$, the trace of the hat matrix. It falls from the rank of $Z$ (33 here, since living area is an exact sum) at α = 0 to 0 as α → ∞; at the CV-chosen α it's about 20.

The lasso has no such formula: its solution is piecewise linear in α, and coordinate descent finds it by repeatedly **soft-thresholding** one coefficient at a time, $b_j \leftarrow \operatorname{sign}(r_j)\max(|r_j| - \alpha, 0)$ for standardised features, where $r_j$ is the least-squares update. The "max(…, 0)" is where exact zeros come from.

</details>

## Summary

- With few rows or correlated features, least squares has high variance: unstable coefficients and test scores that depend on the sample.
- Ridge (L2) shrinks all coefficients smoothly and shares weight between correlated features; it always has a solution.
- The lasso (L1) sets coefficients exactly to zero and so selects features, though which ones can change from sample to sample.
- Elastic Net mixes the two. Standardise the features, and choose α by cross-validation on the training data.
- On 150 Ames houses, the penalties raised the mean test R² from 0.694 to about 0.77 and cut its spread four- to fivefold.

## Data and citation

- Dean De Cock, [Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project](https://jse.amstat.org/v19n3/decock.pdf), *Journal of Statistics Education* 19(3) (2011). Via OpenML ([dataset 43926](https://www.openml.org/d/43926)).

## Further reading

- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., chapter 6 (free online).
- Trevor Hastie, Robert Tibshirani and Martin Wainwright (2015), *[Statistical Learning with Sparsity: The Lasso and Generalizations](https://hastie.su.domains/StatLearnSparsity/)* (free online).
- scikit-learn, [Linear models: Ridge, Lasso and Elastic-Net](https://scikit-learn.org/stable/modules/linear_model.html).

## Navigation

← Previous: [M08-01 Linear regression](../01-linear-regression/) · ↑ [M08 Supervised Learning](../) · Next: [M08-03 Logistic regression](../03-logistic-regression/) →
