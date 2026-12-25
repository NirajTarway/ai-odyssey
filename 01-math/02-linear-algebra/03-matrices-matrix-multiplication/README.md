# Matrices and matrix multiplication

*M02 Linear Algebra · Part 1: Math · Lesson 3 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/03-matrices-matrix-multiplication/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/03-matrices-matrix-multiplication/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/03-matrices-matrix-multiplication/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/03-matrices-matrix-multiplication/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read a dataset as a **matrix** (rows = observations, columns = features) and **transpose** it<br>• compute a **matrix-vector product** two ways: rows dotted with the vector, and a mix of columns<br>• multiply **matrices**, and check the **shape rule** before you do<br>• use the rules: **AB ≠ BA**, the **identity**, associativity, **(AB)ᵀ = BᵀAᵀ**<br>• build the **covariance** and **correlation** matrices as one matrix product, and see why NumPy's `@` is so fast |
| **Before you start** | [Lesson 2: Dot product, norms, angles](../02-dot-product-norms-angles/), [M01-07 Covariance and correlation](../../01-statistics/07-covariance-correlation/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The restaurant tips data ships with Plotly; the airline passengers in the challenge download in a second (with an offline fallback) |

## The picture

![Heatmap of a 20 × 3 matrix: 20 restaurant bills with total, tip and party size, darker for larger values.](images/a-matrix-is-a-table.png)

*A matrix is a table of numbers: one row per bill, one column per measurement. Every dataset you'll use can be seen this way.*

## Why it matters

A dataset is a matrix, and almost every model is a matrix product. A linear regression predicts every row at once with X **w**; a neural-network layer multiplies a batch of inputs by a weight matrix; a covariance matrix is Xᵀ X after centring; attention in a transformer multiplies queries by keys. Knowing what a product means, and which shapes fit, is what lets you read (and debug) machine-learning code.

## Intuition

```
  (m x n) @ (n x p) -> (m x p)          the inner sizes must match;
          └──┬──┘                       the outer sizes give the result
          must match

  entry (i, j) of A B = row i of A  ·  column j of B      (one dot product)

  A x  = x₁ (column 1) + x₂ (column 2) + ...              (a mix of A's columns)
```

**Many predictions at once:** with B the 244 × 2 matrix of (total_bill, size) and **w** = (0.15, 0.20), the single product B **w** predicts the tip for all 244 bills. Putting three weight vectors side by side as a 2 × 3 matrix W scores three tip rules with one product B W.

## Definitions

| Term | Definition |
|---|---|
| **matrix** | a rectangular table of numbers with m rows and n columns (shape m × n) |
| **transpose** Aᵀ | A with rows and columns swapped: entry (i, j) becomes entry (j, i) |
| **matrix-vector product** | A **x**: each entry is a row of A dotted with **x**; equivalently, a mix of A's columns with weights **x** |
| **matrix product** | C = A B with cᵢⱼ = row i of A · column j of B; needs A's columns = B's rows |
| **identity matrix** I | 1s on the diagonal, 0s elsewhere; A I = I A = A |
| **square, diagonal, symmetric** | n × n; non-zero only on the diagonal; equal to its own transpose |
| **covariance matrix** | Xcᵀ Xc / (n − 1) for the centred data Xc: variances on the diagonal, covariances off it |
| **outer product** | a column times a row, (n × 1)(1 × m): an n × m table |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| shape of the numeric tips matrix; of its transpose | 244 × 3; 3 × 244 |
| average squared error of tip ≈ 0.15 × bill + 0.20 × size | 1.51 |
| the same for a generous (0.20, 0.50) and a stingy (0.10, 0) rule | 7.38; 2.08 |
| (3 × 2) @ (2 × 3); (3 × 2) @ (3 × 2) | 3 × 3; an error |
| covariance of bill and tip; variance of the bill | 8.32; 79.25 |
| correlations bill-tip, bill-size, tip-size | 0.68, 0.60, 0.49 |
| 120 × 120 product: Python loops vs NumPy | over a thousand times slower (depends on your computer) |

<details>
<summary><strong>Optional deep dive: four ways to see a matrix product</strong></summary>

### Entry by entry

cᵢⱼ = Σₖ aᵢₖ bₖⱼ: row i of A dotted with column j of B. This is the definition, and what the from-scratch loops compute.

### Column by column

Column j of A B is A times column j of B. So a matrix product is a batch of matrix-vector products, and each column of the result is a mix of A's columns.

### Row by row

Row i of A B is row i of A times B: a mix of B's rows.

### As a sum of outer products

A B = Σₖ (column k of A)(row k of B). Each term is an outer product, a "rank-1" matrix. The exercises' challenge approximates a whole table with a single outer product, and the SVD (Lesson 8) writes any matrix as a sum of them.

### Why the order matters

A B means "apply B, then A" when the matrices act on vectors: (A B) **x** = A (B **x**). Stretching then rotating is usually not the same as rotating then stretching, which is why A B ≠ B A in general. Lesson 4 shows this with pictures.

</details>

## Summary

- A **matrix** is a table of numbers; a dataset is a matrix with one row per observation.
- **A x** is a stack of dot products (row picture) and a mix of A's columns (column picture).
- **A B** needs matching inner sizes; entry (i, j) is row i of A dotted with column j of B.
- **Order matters** (AB ≠ BA); the **identity** changes nothing; products are **associative**; **(AB)ᵀ = BᵀAᵀ**.
- **Covariance and correlation matrices** are one product of the prepared data with its transpose.
- NumPy's `@` is thousands of times faster than Python loops, which is why ML code is written with matrix products.

## Further reading

- G. Sanderson (3Blue1Brown), [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra), chapters 3-4: "Linear transformations and matrices" and "Matrix multiplication as composition".
- S. Boyd and L. Vandenberghe (2018), [*Introduction to Applied Linear Algebra*](https://web.stanford.edu/~boyd/vmls/) (free PDF), chapters 6 and 10: matrices, matrix-vector and matrix-matrix multiplication.
- G. Strang, [*Introduction to Linear Algebra*](https://math.mit.edu/~gs/linearalgebra/) and the MIT 18.06 lectures, lecture 3: the four ways to multiply matrices.
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/) (free PDF), section 2.2: matrices.
- Data: restaurant tips (Bryant and Smith, 1995) bundled with Plotly as `px.data.tips()`; monthly airline passengers 1949-1960 (Box and Jenkins) via seaborn.

## Navigation

← Previous: [M02-02 Dot product, norms, angles, cosine similarity](../02-dot-product-norms-angles/) · Next: [M02-04 Matrices as transformations](../04-matrices-transformations/) →
