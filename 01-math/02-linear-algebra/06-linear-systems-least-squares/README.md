# Solving linear systems and least squares

*M02 Linear Algebra · Part 1: Math · Lesson 6 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/06-linear-systems-least-squares/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/06-linear-systems-least-squares/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/06-linear-systems-least-squares/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/06-linear-systems-least-squares/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • write a set of linear equations as one matrix equation A **x** = **b**, and solve it<br>• see why data gives **more equations than unknowns**, so there's usually **no exact solution**<br>• find the **least-squares** solution: the smallest sum of squared errors<br>• see least squares as a **projection**, and derive the **normal equations** Aᵀ A **x** = Aᵀ **b**<br>• fit a line, a plane and a curve to real data: your first **linear regression** |
| **Before you start** | [Lesson 3: Matrices](../03-matrices-matrix-multiplication/) and [Lesson 5: Determinant, inverse, rank](../05-determinant-inverse-rank/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The tips data ships with Plotly; the challenge's airline passenger data downloads once (a few KB) with an offline fallback |

## The picture

![Two straight lines, x1 + 2·x2 = 5 and 3·x1 − x2 = 1, crossing at the solution (1, 2).](images/two-equations.png)

*Two equations are two lines, and the solution is where they cross. With noisy data they don't, and least squares finds the best compromise.*

## Why it matters

Linear regression, the first model of almost every data science course, is least squares. So is the last layer of many neural networks when it's trained with squared error. Data always gives you more rows (equations) than weights (unknowns), and noisy rows never agree exactly, so "solve A **x** = **b**" becomes "find the **x** that comes closest". This lesson shows what "closest" means, why the answer is a projection, and how NumPy computes it reliably.

## Intuition

```
  n data points, k weights:   A x = b   with A n x k, n > k   ->   usually no exact solution

  least squares:   minimise  ||b - A x||²  =  sum of squared residuals (SSE)

  normal equations:   Aᵀ A x = Aᵀ b        residual r = b - A x  is perpendicular to every column:  Aᵀ r = 0

  in NumPy:   x = np.linalg.lstsq(A, b, rcond=None)[0]
```

**The tips:** the 244 restaurant bills give 244 equations in two unknowns. Least squares picks tip = 0.920 + 0.1050 × bill, with a sum of squared errors of 252.79; the "15% rule" scores 291.97.

## Definitions

| Term | Definition |
|---|---|
| **linear system** | equations a₁ x₁ + … + aₖ xₖ = b, one per row; written A **x** = **b** |
| **overdetermined system** | more equations than unknowns; with noisy data it has no exact solution |
| **residual** | **r** = **b** − A **x**: what the model gets wrong on each row |
| **SSE** | sum of squared errors, ‖**r**‖²; least squares makes it as small as possible |
| **least-squares solution** | the **x** with the smallest SSE; A **x** is the projection of **b** onto the column space of A |
| **normal equations** | Aᵀ A **x** = Aᵀ **b**: the k × k system whose solution is the least-squares **x** |
| **R²** | 1 − SSE / SST: the share of the variation in **b** the model explains |
| **design matrix** | the matrix A whose columns are the model's inputs (ones for the intercept, features, powers, dummies) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| best line for the tips; its SSE vs the 15% rule | tip = 0.920 + 0.1050 × bill; 252.79 vs 291.97 |
| R² of that line; the squared correlation | 0.457; 0.457 (always equal for a line with an intercept) |
| plane with bill and party size | tip = 0.669 + 0.0927 × bill + 0.193 × size, SSE 247.55 |
| line forced through 0 (no intercept column) | tip = 0.1437 × bill, SSE 287.5 |
| condition number of A vs Aᵀ A | 53 vs 2,814: forming Aᵀ A squares it |
| line through (1, 1), (2, 2), (3, 2) | y = 0.667 + 0.5 x, SSE 1/6 (exercise 1) |

<details>
<summary><strong>Optional deep dive: how least squares is really computed</strong></summary>

### Why not the normal equations?

Aᵀ A has the **square** of A's condition number, so solving the normal equations loses about twice as many digits to rounding. For small, well-behaved problems that's harmless; for nearly collinear features it isn't.

### QR decomposition

Write A = Q R with orthonormal columns in Q and an upper-triangular R. Then the least-squares solution solves R **x** = Qᵀ **b**, a triangular system, and the condition number is never squared. Many statistics packages use this.

### SVD

`np.linalg.lstsq` uses the singular value decomposition (Lesson 8). It also handles rank-deficient A: it returns the shortest solution among the infinitely many, and `rcond` decides which tiny singular values count as zero.

### Gradient descent

Instead of solving anything, start anywhere and step downhill on the SSE (the playground animates it). It's slower here, but it's the method that scales to neural networks with millions of weights, where no formula exists.

### Statistics view

If the errors are independent with constant variance, least squares gives the best linear unbiased estimates (the Gauss-Markov theorem); if they're also normal, it's the maximum-likelihood estimate. Squaring is also why one outlier can drag the line a long way (playground section 6).

</details>

## Summary

- A set of linear equations is one matrix equation A **x** = **b**; square and invertible means one exact answer.
- Data gives **more equations than unknowns**; least squares picks the **x** with the smallest sum of squared residuals.
- Geometrically, A **x** is the **projection** of **b** onto the columns of A, and the residual is perpendicular to every column: **Aᵀ A x = Aᵀ b**.
- Lines, planes and polynomial curves are all **linear in the weights**, so all of them are least-squares problems.
- Use `np.linalg.lstsq` (or `solve` on the normal equations for small, well-conditioned problems), include an intercept column, and judge a model on **data it hasn't seen**.

## Further reading

- G. Strang, [*Introduction to Linear Algebra*](https://math.mit.edu/~gs/linearalgebra/), chapter 4: orthogonality, projections and least squares.
- S. Boyd and L. Vandenberghe (2018), [*Introduction to Applied Linear Algebra*](https://web.stanford.edu/~boyd/vmls/) (free PDF), chapters 12-13: least squares and least-squares data fitting.
- G. James, D. Witten, T. Hastie and R. Tibshirani, [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free PDF), chapter 3: linear regression.
- G. Sanderson (3Blue1Brown), [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra), chapter 7: inverse matrices, column space and null space.
- Data: restaurant tips (Bryant and Smith, 1995) bundled with Plotly; monthly airline passengers 1949-1960 (Box and Jenkins, 1976) via seaborn.

## Navigation

← Previous: [M02-05 Determinant, inverse, rank](../05-determinant-inverse-rank/) · Next: [M02-07 Eigenvalues and eigenvectors](../07-eigenvalues-eigenvectors/) →
