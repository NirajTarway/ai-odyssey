# Determinant, inverse, rank

*M02 Linear Algebra · Part 1: Math · Lesson 5 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/05-determinant-inverse-rank/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/05-determinant-inverse-rank/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/05-determinant-inverse-rank/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/05-determinant-inverse-rank/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read the **determinant** as the area (2D) or volume (3D) factor of a matrix, with a sign for flips<br>• **undo** a matrix with its **inverse**, and solve equations with `np.linalg.solve`<br>• recognise **singular** and **nearly singular** matrices, and measure trouble with the **condition number**<br>• find the **rank** of a matrix or a dataset<br>• spot **duplicated and collinear features**, and see what they do to a regression |
| **Before you start** | [Lesson 4: Matrices as transformations](../04-matrices-transformations/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The California housing data downloads once (about 400 KB) with an offline fallback; the tips data ships with Plotly |

## The picture

![The letter F after four matrices with determinants 3, 1, −1 and 0. With determinant 0 it collapses onto a line.](images/area-factor.png)

*The determinant tells how much areas grow. Negative: the picture is flipped. Zero: it's flattened, and nothing can undo that.*

## Why it matters

Linear regression, and much of machine learning, ends up solving equations with a matrix built from the data. Whether those equations have one answer, many answers or no stable answer depends on the matrix's determinant, rank and condition number. A duplicated column, a set of one-hot dummies plus an intercept, or two nearly identical features all make the matrix singular or nearly so, and the model's weights become meaningless. This lesson gives you the tools to notice that, and to fix it.

## Intuition

```
  det [[a, b], [c, d]] = ad - bc        |det| = area factor     det < 0: flipped     det = 0: flattened

  M⁻¹ M = I        [[a, b], [c, d]]⁻¹ = 1/(ad - bc) · [[d, -b], [-c, a]]        (BA)⁻¹ = A⁻¹ B⁻¹

  rank = number of independent columns          square M is invertible  ⇔  full rank  ⇔  det ≠ 0
```

**A duplicated feature:** add income in dollars next to income in $10,000s, and the housing feature matrix has 5 columns but rank 4. Two completely different weight vectors then give exactly the same predictions (average squared error 0.6497 either way).

## Definitions

| Term | Definition |
|---|---|
| **determinant** | the signed area (2D) or volume (3D) factor of a square matrix; det(AB) = det(A) det(B) |
| **inverse** M⁻¹ | the matrix that undoes M: M⁻¹ M = M M⁻¹ = I; exists only for square matrices with det ≠ 0 |
| **singular matrix** | a square matrix with det = 0: it flattens space and has no inverse |
| **condition number** | how much a matrix can magnify small errors; about 1 is ideal, huge means nearly singular |
| **rank** | the number of independent columns (= independent rows) = the dimension of the matrix's output |
| **full rank** | rank as large as possible: min(rows, columns) |
| **null space** | all vectors **v** with M **v** = **0**; non-zero ones exist exactly when the columns are dependent |
| **multicollinearity** | features that are (nearly) linear combinations of each other |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| det A, det B, det(AB) for A = [[2, 1], [0, 3]], B = [[1, −1], [2, 1]] | 6, 3, 18 |
| inverse of [[2, 1], [1, 1]]; solution of M **x** = (5, 3) | [[1, −1], [−1, 2]]; **x** = (2, 1) |
| condition number of [[1, 1], [1, 1 + ε]] for ε = 1, 0.1, 0.001 | about 7, 42, 4,002 |
| housing features + income in dollars: columns, rank | 5, 4 |
| MedInc's weight without / with a rounded copy of it | 0.44 / 0.90 (the copy takes −0.46 per $10,000) |
| det and condition number of 0.1 × I (10 × 10) | 10⁻¹⁰, 1: small det, perfectly fine |

<details>
<summary><strong>Optional deep dive: how computers find determinants, inverses and ranks</strong></summary>

### Row reduction

Subtracting a multiple of one row from another doesn't change the determinant. Doing this until the matrix is triangular (LU decomposition) leaves a matrix whose determinant is the product of its diagonal. This takes about n³ steps, far fewer than the n! of the cofactor formula. NumPy's `det`, `solve` and `inv` all use it.

### Why `solve` beats `inv`

`np.linalg.solve(A, b)` does one LU decomposition and two cheap triangular solves. Forming A⁻¹ first takes about three times the work and adds rounding error. Even the normal equations of least squares are better solved without an explicit inverse (Lesson 6).

### Rank with rounding errors

In floating point, a rank-deficient matrix rarely has exact zeros. `np.linalg.matrix_rank` uses the singular values (Lesson 8) and counts those above a small tolerance. The condition number is the ratio of the largest to the smallest singular value.

### Rank-nullity

For an m × n matrix, rank + (dimension of the null space) = n. Every lost direction in the output is a direction in the input that gets sent to zero.

</details>

## Summary

- The **determinant** is the area or volume factor; negative means flipped, 0 means flattened.
- The **inverse** undoes a matrix; solve systems with `np.linalg.solve`, not `inv`.
- **Singular** matrices (det = 0) have no inverse; **nearly singular** ones have a huge condition number and unstable answers.
- **Rank** counts independent directions. Square matrices are invertible exactly when they have full rank.
- **Duplicated or collinear features** (including the dummy-variable trap) lower the rank of a data matrix; drop the redundancy or regularise (ridge).

## Further reading

- G. Sanderson (3Blue1Brown), [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra), chapters 6-7: "The determinant" and "Inverse matrices, column space and null space".
- S. Boyd and L. Vandenberghe (2018), [*Introduction to Applied Linear Algebra*](https://web.stanford.edu/~boyd/vmls/) (free PDF), chapter 11: matrix inverses.
- G. Strang, [*Introduction to Linear Algebra*](https://math.mit.edu/~gs/linearalgebra/), chapters 2-3 and 5: elimination, the four subspaces, determinants.
- G. James, D. Witten, T. Hastie and R. Tibshirani, [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free PDF), section 3.3.3: collinearity; section 6.2.1: ridge regression.
- Data: California Housing (Pace and Barry, 1997) via scikit-learn's `fetch_california_housing`; restaurant tips (Bryant and Smith, 1995) bundled with Plotly.

## Navigation

← Previous: [M02-04 Matrices as transformations](../04-matrices-transformations/) · Next: [M02-06 Solving linear systems and least squares](../06-linear-systems-least-squares/) →
