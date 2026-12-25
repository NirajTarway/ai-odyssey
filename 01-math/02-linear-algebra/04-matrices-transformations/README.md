# Matrices as transformations

*M02 Linear Algebra · Part 1: Math · Lesson 4 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/04-matrices-transformations/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/04-matrices-transformations/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/04-matrices-transformations/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/04-matrices-transformations/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read a 2 × 2 matrix as a **transformation** of the plane, and see what it does from its **columns**<br>• build **scaling, rotation, reflection, shear and projection** matrices<br>• transform a **picture** by multiplying all its pixel coordinates at once<br>• combine moves by **multiplying** matrices, and explain why the order matters<br>• use **ad − bc** as the area factor, warp a **cube** in 3D, and rotate a data cloud to remove a correlation |
| **Before you start** | [Lesson 1: Vectors](../01-vectors/), [Lesson 3: Matrices and matrix multiplication](../03-matrices-matrix-multiplication/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The photo ships with Matplotlib (with a drawn fallback); the penguins download in a second (with an offline fallback) |

## The picture

![The letter F after six matrix transformations: scaling, rotating by 30°, reflecting, shearing, projecting onto a line, and rotating by 90°.](images/six-moves.png)

*Four numbers move a whole picture. Can you predict what each matrix does to the F?*

## Why it matters

Every matrix is a way of moving space: stretching, turning, tilting or flattening it. Seeing matrices this way explains what a neural-network layer does to its inputs (it warps them), how images are augmented for training (rotations, shears, zooms and flips), what standardising and PCA do to a dataset (scale, rotate, project), and why some matrices can't be undone (they flatten space). It's also the picture behind the next four lessons: determinants, inverses, eigenvectors and the SVD.

## Intuition

```
  M = [[a, b],      (1, 0) lands on (a, c): the 1st column
       [c, d]]      (0, 1) lands on (b, d): the 2nd column
                    every other point follows: M x = x₁ (column 1) + x₂ (column 2)

  rotate by θ:  [[cos θ, -sin θ],      reflect:  [[-1, 0],     shear:  [[1, k],     project:  [[1, 0],
                 [sin θ,  cos θ]]                  [ 0, 1]]             [0, 1]]               [0, 0]]

  first B, then A  =  A B   (read right to left)          area factor = |ad - bc|
```

**A photo is a matrix of points:** the 4,800 pixel coordinates of Grace Hopper's portrait form a 2 × 4,800 matrix, and one product `M @ POINTS` rotates, shears or mirrors the whole picture.

## Definitions

| Term | Definition |
|---|---|
| **linear transformation** | a move of the plane (or space) that keeps the origin fixed and keeps grid lines straight, parallel and evenly spaced; every matrix is one |
| **basis vectors** | (1, 0) and (0, 1) in 2D; a matrix's columns are where they land |
| **rotation** | turns everything by an angle; keeps lengths and angles; its transpose turns it back |
| **reflection** | a mirror image; ad − bc = −1 |
| **shear** | slides each line sideways in proportion to its distance from an axis; keeps area |
| **projection** | flattens space onto a line or plane; P P = P; ad − bc = 0, so it can't be undone |
| **composition** | doing one transformation after another: the matrix product, read right to left |
| **determinant (2 × 2)** | ad − bc: the area factor, negative when the shape is flipped |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| where M = [[2, 1], [0, 1]] sends (1, 2) | (4, 2) = 1 × column 1 + 2 × column 2 |
| rotation(30) | [[0.866, −0.5], [0.5, 0.866]] |
| "rotate 90°, then stretch x by 2" vs the other order | S R = [[0, −2], [1, 0]] vs R S = [[0, −1], [2, 0]] |
| area of the F (2.10) after scale (2, 0.5), rotation, shear, reflection, projection | 2.10, 2.10, 2.10, 2.10 (flipped), 0 |
| penguins' bill vs flipper length, standardised, then rotated by −45° | correlation 0.656 becomes 0; variances 1.656 and 0.344 |

<details>
<summary><strong>Optional deep dive: linearity, homogeneous coordinates and orthogonal matrices</strong></summary>

### What "linear" means

A transformation T is linear when T(**u** + **v**) = T(**u**) + T(**v**) and T(c **v**) = c T(**v**). Every matrix satisfies these, and every linear transformation of ℝⁿ is a matrix: its columns are T applied to the basis vectors. That's why "know where the basis vectors go" is enough.

### Shifts need an extra coordinate

A shift by (h, k) is not linear (it moves the origin). Graphics software writes each point as (x, y, 1) and uses the 3 × 3 matrix [[a, b, h], [c, d, k], [0, 0, 1]]: now shifts, rotations and scalings all multiply together. These are **homogeneous coordinates**; such moves are called **affine**.

### Orthogonal matrices

A matrix Q with Qᵀ Q = I keeps all lengths and angles: rotations and reflections. Its inverse is just its transpose. The eigenvectors of a symmetric matrix (Lesson 7) and the U and V of the SVD (Lesson 8) are orthogonal matrices.

### Why the area factor is ad − bc

The unit square becomes the parallelogram spanned by the columns (a, c) and (b, d). Its area is the area of the bounding rectangle minus the corner triangles and rectangles, which simplifies to |ad − bc|. Lesson 5 extends this to n dimensions.

</details>

## Summary

- A matrix **moves every point**; its **columns are where the basis vectors land**.
- Scale, rotate, reflect, shear and project are all matrices; **projections can't be undone**.
- A picture or a dataset is a matrix of points, so **one product transforms all of it**.
- **One move after another = matrix product, read right to left**; usually AB ≠ BA.
- **|ad − bc|** is the area factor; a negative sign means a flip, and 0 means space was flattened.
- **Rotating standardised data** by the right angle removes the correlation: the idea behind PCA.

## Further reading

- G. Sanderson (3Blue1Brown), [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra), chapters 3-5: "Linear transformations and matrices", "Matrix multiplication as composition" and "Three-dimensional linear transformations".
- S. Boyd and L. Vandenberghe (2018), [*Introduction to Applied Linear Algebra*](https://web.stanford.edu/~boyd/vmls/) (free PDF), section 7.1: geometric transformations.
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/) (free PDF), sections 2.7 and 3.9: linear mappings and rotations.
- SciPy documentation, [`scipy.ndimage.affine_transform`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.affine_transform.html): image transformation by inverse mapping.
- Data: portrait of Grace Hopper (US Navy photo, public domain), included with Matplotlib's sample data; Palmer Penguins (Gorman, Williams and Fraser, 2014; CC0) via seaborn.

## Navigation

← Previous: [M02-03 Matrices and matrix multiplication](../03-matrices-matrix-multiplication/) · Next: [M02-05 Determinant, inverse, rank](../05-determinant-inverse-rank/) →
