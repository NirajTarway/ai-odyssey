# Linear regression

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 1 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/01-linear-regression/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/01-linear-regression/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/01-linear-regression/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/01-linear-regression/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • write down the linear model and its loss, the **mean squared error**<br>• solve it with the **normal equations** and with **gradient descent**, from scratch<br>• fit it with scikit-learn's `LinearRegression`, and check that all three agree<br>• **interpret** coefficients: units, "holding the others fixed", standardised coefficients, bootstrap intervals<br>• recognise **multicollinearity** (VIF) and why coefficients can flip sign<br>• check the **assumptions** with **residual diagnostics** |
| **Before you start** | [M07-05 Regression metrics](../../07-ml-foundations/05-regression-metrics/); the maths in [M02-06 Least squares](../../../01-math/02-linear-algebra/06-linear-systems-least-squares/) and [M03-07 Gradient descent](../../../01-math/03-calculus/07-gradient-descent/) |
| **Time** | about 70 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | California Housing (20,640 districts, 1990 census; downloaded by scikit-learn). Without internet, a simulated stand-in with the same columns, and the notebooks say so |

## The picture

![Contour map of the error of every straight line by intercept and slope: one long valley with a star at the best line.](images/loss-of-every-line.png)

*Every point on this map is a line through the data. Linear regression is the search for the star.*

## Why it matters

Linear regression is the first model to try for predicting a number and the baseline every other model is compared with. It's fast, hard to overfit when there are many more rows than features, and its coefficients say how the prediction changes with each feature. It also shows, in the simplest setting, how training works: a loss, and a way of finding its minimum.

## Intuition

A linear regression draws the flat surface (a line, a plane, a hyperplane) that comes closest to the data, measuring "closest" by the average squared vertical distance. That average is a bowl-shaped function of the coefficients with a single lowest point. The normal equations jump straight to it; gradient descent walks down to it. Each coefficient is the slope of the surface in one feature's direction while all the others are held still, which is why correlated features make the slopes hard to read. Whatever the surface misses ends up in the residuals, and their patterns show what a flat surface can't capture.

## Results from the lesson

| Topic | Finding |
|---|---|
| one feature | value = 0.443 + 0.420 × income: +$42,000 per $10,000 of median income; test R² 0.447, RMSE 0.849 |
| normal equations vs scikit-learn vs gradient descent | the same coefficients for all 8 features (gradient descent within 10⁻¹⁴) |
| gradient descent | standardised features: learning rate 0.3 converges in 65 steps, 0.5 diverges (limit 0.494); raw features: limit 3 × 10⁻⁷ and a curvature ratio of 6 × 10¹⁰ |
| all eight features | test R² 0.594, RMSE 0.727 (training R² 0.609: little overfitting, much bias) |
| coefficients | +$43,300 per $10,000 of income, −$42,000 per degree north; standardised: latitude −0.90, longitude −0.87, income +0.83 |
| sign flips | rooms: +0.071 alone, −0.035 with income, −0.229 with bedrooms; VIFs 8.7 (rooms), 7.3 (bedrooms), 9.3 and 9.0 (latitude, longitude) |
| residuals | curved (mean +0.23, −0.15, +0.22 from low to high predictions), a funnel (spread 0.48 → 0.87), skewed (1.07); 58 negative predictions |
| capped values | 992 districts (4.8%) at $500,000: residual +1.09 on average |
| location | too low by 0.18 around San Francisco and 0.14 around Los Angeles, too high by 0.39 in the Central Valley |

## The playground

| Section | What you do |
|---|---|
| The plane in 3D | rotate the regression plane over income and house age; a slider runs gradient descent from a flat plane to the best one (works without a kernel) |
| Move the plane yourself | set the intercept and both slopes and compare your MSE with the best, on a 3D view and the MSE bowl |
| Residual explorer | residuals against any feature, with binned means and spreads (works without a kernel) |
| Coefficient flip lab | add features group by group and watch the standardised coefficients swing while R² rises (works without a kernel) |
| **Train it live** | press ▶ and watch gradient descent turn the line and roll down the loss valley |
| Quiz: read the regression | seven questions on coefficients, residuals and assumptions |

## Exercises

1. The normal equations with income and house age: −0.105 + 0.434 × income + 0.0174 × age.
2. Read the coefficients: +$65,000 for $15,000 more income; the top three standardised coefficients.
3. Gradient descent with a stopping rule: 372 steps at rate 0.3; the fastest rate is a little below the limit 0.494.
4. Residual diagnostics on the test set: capped districts (4.5%) have RMSE 1.79 vs 0.635; a funnel of 1.45.
5. Untangle rooms and bedrooms: without bedrooms, rooms turn positive (+0.017) for 0.016 less R².
6. Challenge: transformed features (logs, ratios, income², distances to coastal cities) bring the CV RMSE from 0.728 to 0.652 with a plain linear regression.

## Choosing at a glance

| If... | Then |
|---|---|
| you need a first model for a number | linear regression, as the baseline |
| you want to compare coefficients | standardise the features first |
| features are strongly correlated (VIF > 5 to 10) | interpret them together, drop one, or regularise (M08-02) |
| you train with gradient descent | scale the features; keep the learning rate below 2 / largest curvature |
| residuals curve | add transformed features (logs, squares) or use a non-linear model |
| residuals fan out | consider a log target, or report errors in relative terms |
| you need intervals but the residuals aren't normal | the bootstrap |

<details>
<summary><b>Deep dive: why the normal equations work, and when not to use them</b></summary>

The MSE is $\frac{1}{n}\lVert y - Ab\rVert^2$, a quadratic function of $b$. Its gradient, $-\frac{2}{n}A^\top(y - Ab)$, is zero exactly when $A^\top A b = A^\top y$; because $A^\top A$ is positive semi-definite, that point is a minimum. Geometrically, $Ab$ is the projection of $y$ onto the space spanned by the columns of $A$, and the residual is perpendicular to every column (M02-06).

Solving the normal equations by forming $A^\top A$ squares the condition number of $A$: for the raw California features, the condition number of $A^\top A$ is about 6 × 10¹⁰, so round-off errors can be amplified that much. `np.linalg.lstsq` and scikit-learn work on $A$ itself (via a QR or SVD decomposition), which is far more accurate. If a feature is an exact combination of others, $A^\top A$ can't be inverted at all; `lstsq` still returns the minimum-norm solution.

Gradient descent's speed depends on the same eigenvalues: the step size must be below $2/\lambda_{\max}$, and the number of steps grows with $\lambda_{\max}/\lambda_{\min}$, the condition number of $\frac{2}{n}A^\top A$. Standardising the features shrinks that ratio from 6 × 10¹⁰ to 45. For linear regression with a few thousand features, a direct solve is usually faster; gradient descent (and its stochastic versions) wins for huge or streaming data, and it's the only option for models without a closed form.

</details>

## Summary

- Linear regression predicts $b_0 + b_1x_1 + \dots + b_px_p$ and minimises the MSE, a convex bowl.
- Normal equations (one solve) and gradient descent (many steps, scaled features) reach the same coefficients as scikit-learn.
- A coefficient is the change per unit of its feature with the others fixed; standardise to compare; correlated features make single coefficients unstable.
- Residual plots reveal curvature, a funnel of growing errors, capped targets and regional errors, each a hint for a better model.

## Data and citation

- Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291-297. From the 1990 U.S. census, distributed with scikit-learn (`fetch_california_housing`).

## Further reading

- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., chapter 3 (free online).
- scikit-learn, [Ordinary least squares](https://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares).
- scikit-learn, [Common pitfalls in the interpretation of coefficients of linear models](https://scikit-learn.org/stable/auto_examples/inspection/plot_linear_model_coefficient_interpretation.html).

## Navigation

← Previous: [M07-09 Pipelines and reproducibility](../../07-ml-foundations/09-pipelines-reproducibility/) · ↑ [M08 Supervised Learning](../) · Next: [M08-02 Ridge, Lasso and Elastic Net](../02-ridge-lasso-elastic-net/) →
