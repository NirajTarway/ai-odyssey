# Eigenvalues and eigenvectors

*M02 Linear Algebra · Part 1: Math · Lesson 7 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/07-eigenvalues-eigenvectors/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/07-eigenvalues-eigenvectors/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/07-eigenvalues-eigenvectors/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/07-eigenvalues-eigenvectors/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see that a matrix turns most vectors but leaves a few **directions** on their own line<br>• read **A v = λ v**: an **eigenvector** is only stretched, by its **eigenvalue**<br>• find eigenvalues by hand for a 2 × 2 matrix, and with `np.linalg.eig` / `np.linalg.eigh`<br>• explain why repeated multiplication ends up along the top eigenvector (power iteration, Markov chains, PageRank)<br>• find the **main directions of a dataset** as the eigenvectors of its covariance matrix |
| **Before you start** | [Lesson 4: Matrices as transformations](../04-matrices-transformations/) and [Lesson 5: Determinant, inverse, rank](../05-determinant-inverse-rank/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The penguins data downloads once (about 15 KB), with an offline fallback |

## The picture

![Many arrows before and after multiplication by a matrix. Most turn; the two thick red ones only stretch, or stay as they are, along their own line.](images/arrows-that-keep-their-line.png)

*Multiply by a matrix and nearly every arrow turns. The few that don't are its eigenvectors.*

## Why it matters

Eigenvectors are the directions in which a matrix acts most simply: it only stretches them. That makes them the natural axes for understanding what a matrix does. Applied to a **covariance matrix**, they are the main directions of the data, the basis of PCA. Applied to a **transition or link matrix**, the eigenvector with eigenvalue 1 is the long-run state of a Markov chain, or Google's PageRank. And the **size of the eigenvalues** decides whether repeated multiplication explodes, vanishes or settles, which matters for training neural networks.

## Intuition

```
  A v = λ v          v: a direction A doesn't turn          λ: how much A stretches it (negative = flipped)

  find λ:  det(A − λ I) = 0          then v:  (A − λ I) v = 0

  Σ λ = trace(A)        Π λ = det(A)        A = V Λ V⁻¹   ⇒   Aᵏ = V Λᵏ V⁻¹

  covariance matrix C:   eigenvectors = main directions of the data,  eigenvalues = variance along them
```

**A = [[2, 1], [1, 2]]** stretches the diagonal (1, 1) by 3 and leaves (1, −1) unchanged (λ = 1); every other direction is turned towards (1, 1).

## Definitions

| Term | Definition |
|---|---|
| **eigenvector** | a non-zero vector **v** with A **v** = λ **v**: A only stretches (or flips) it |
| **eigenvalue** | the stretch factor λ of an eigenvector; can be negative, zero or complex |
| **characteristic equation** | det(A − λ I) = 0; its roots are the eigenvalues |
| **eigendecomposition** | A = V Λ V⁻¹, with eigenvectors in the columns of V and eigenvalues on the diagonal of Λ |
| **symmetric matrix** | A = Aᵀ; always has real eigenvalues and perpendicular eigenvectors (use `eigh`) |
| **power iteration** | repeatedly multiply by A and rescale; converges to the eigenvector with the largest eigenvalue (in size) |
| **stationary distribution** | the eigenvector with eigenvalue 1 of a Markov chain's transition matrix |
| **principal directions** | the eigenvectors of a covariance matrix: the axes along which the data vary most |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| eigenvalues and eigenvectors of [[2, 1], [1, 2]] | 3 along (1, 1); 1 along (1, −1) |
| eigenvalues of stretch, shear, reflection, projection, rotation | (3, 0.5); (1, 1) with one direction; (1, −1); (1, 0); complex |
| bill length and flipper length (standardised): eigenvalues | 1.656 and 0.344 = 1 ± r; the first carries 82.8% |
| bill length, flipper length, body mass: variance shares | 80.7%, 15.1%, 4.1%; direction 1 is "overall size" |
| raw (unstandardised) penguin measurements | the top direction is body mass alone, with 99.99% of the variance |
| power iteration on [[2, 1], [1, 2]] | locks onto (0.707, 0.707) within a few steps; stretch 3 |

<details>
<summary><strong>Optional deep dive: how eigenvalues are really computed</strong></summary>

### Not with the characteristic polynomial

For anything bigger than 2 × 2 or 3 × 3, finding the roots of det(A − λ I) is slow and numerically fragile. Libraries use the **QR algorithm**: repeatedly factor A = QR and form RQ, which keeps the same eigenvalues and converges to a triangular matrix with the eigenvalues on its diagonal. `np.linalg.eig` and `eigh` call LAPACK routines that do this.

### Large sparse matrices

For huge matrices (the web, social networks), only a few eigenvectors are needed. **Power iteration** and its refinements (Lanczos, Arnoldi; `scipy.sparse.linalg.eigs`) use only matrix-vector products, so they never store the whole matrix densely.

### The spectral theorem

Every real symmetric matrix can be written A = Q Λ Qᵀ with an orthogonal Q: a rotation, a stretch along the axes, and the rotation back. Covariance matrices also have eigenvalues ≥ 0 (they are positive semi-definite), because no direction can have negative variance.

### Complex eigenvalues

A rotation has eigenvalues cos θ ± i sin θ. In general, complex eigenvalues of a real matrix come in conjugate pairs and signal a rotating component; their size |λ| still controls growth or decay under repeated multiplication.

### From eigenvectors to the SVD

Non-square matrices don't have eigenvectors, but Aᵀ A and A Aᵀ are square and symmetric. Their eigenvectors give the **singular value decomposition** (Lesson 8), which works for every matrix.

</details>

## Summary

- An **eigenvector** is a direction a matrix only stretches: **A v = λ v**; λ is its **eigenvalue**.
- By hand: solve **det(A − λ I) = 0**, then (A − λ I) **v** = **0**. Check with trace = Σ λ and det = Π λ.
- In NumPy: `np.linalg.eig` for any square matrix, `np.linalg.eigh` for symmetric ones. Eigenvectors are the **columns**, and their signs are arbitrary.
- Multiplying again and again turns vectors towards the **largest eigenvalue's** eigenvector: power iteration, Markov chains and PageRank.
- The eigenvectors of a **covariance matrix** are the data's main directions, and the eigenvalues are the variances along them. Standardise first when the units differ.

## Further reading

- G. Sanderson (3Blue1Brown), [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra), chapter 14: "Eigenvectors and eigenvalues".
- G. Strang, [*Introduction to Linear Algebra*](https://math.mit.edu/~gs/linearalgebra/), chapter 6: eigenvalues and eigenvectors.
- S. Boyd and L. Vandenberghe (2018), [*Introduction to Applied Linear Algebra*](https://web.stanford.edu/~boyd/vmls/) (free PDF): linear dynamical systems and Markov models (chapter 9).
- L. Page, S. Brin, R. Motwani and T. Winograd (1999), *The PageRank Citation Ranking: Bringing Order to the Web*, Stanford InfoLab technical report.
- Data: Palmer Penguins (Gorman, Williams and Fraser, 2014; Horst, Hill and Gorman, 2020) via seaborn; the weather chain and the 11-page web are made up for teaching.

## Navigation

← Previous: [M02-06 Solving linear systems and least squares](../06-linear-systems-least-squares/) · Next: [M02-08 SVD and PCA](../08-svd-and-pca/) →
