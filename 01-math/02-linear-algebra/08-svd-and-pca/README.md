# SVD and the connection to PCA

*M02 Linear Algebra · Part 1: Math · Lesson 8 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/08-svd-and-pca/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/08-svd-and-pca/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/08-svd-and-pca/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/08-svd-and-pca/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see **every** matrix as a rotation, a stretch along the axes and another rotation: **A = U Σ Vᵀ**<br>• compute the SVD with `np.linalg.svd`, and connect it to eigenvectors<br>• write a matrix as a sum of **rank-1 layers**, and keep the biggest ones: the best **low-rank approximation**<br>• compress (and denoise) a photo with a few dozen layers<br>• run **principal component analysis (PCA)** with the SVD, and read its components, scores and scree plot |
| **Before you start** | [Lesson 4: Matrices as transformations](../04-matrices-transformations/) and [Lesson 7: Eigenvalues and eigenvectors](../07-eigenvalues-eigenvectors/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The photo ships with Matplotlib and the wine data with scikit-learn; the penguins data downloads once (about 15 KB), with an offline fallback |

## The picture

![A portrait rebuilt from 1, 5, 20, 50 and all 512 SVD layers. With 20 layers, 7% of the numbers, the face is clearly recognisable.](images/photo-in-layers.png)

*A photo rebuilt from its most important layers: 7% of the numbers already give a recognisable face (Grace Hopper, computer pioneer).*

## Why it matters

The SVD is the Swiss army knife of linear algebra. It works for every matrix, it ranks a matrix's directions by importance, and it gives the best possible approximation with fewer numbers. That one idea powers **PCA** (compressing and visualising data with many features), **recommender systems** (a few taste factors per user and per item), **image compression and denoising**, the **least-squares solver** inside NumPy, and low-rank tricks for fine-tuning large neural networks.

## Intuition

```
  A = U Σ Vᵀ          Vᵀ: rotate   →   Σ: stretch by σ1 ≥ σ2 ≥ ... ≥ 0   →   U: rotate         A vᵢ = σᵢ uᵢ

  A = σ1 u1 v1ᵀ + σ2 u2 v2ᵀ + ...          keep the first k layers  =  best rank-k approximation

  PCA:  centre (and usually standardise) X,  then  X = U Σ Vᵀ
        rows of Vᵀ = principal directions,   σ² / (n − 1) = variances,   U Σ = X V = scores
```

**The photo:** a 600 × 512 portrait has 512 layers. 20 of them (7.2% of the numbers) keep 96.6% of its energy and a clearly recognisable face.

## Definitions

| Term | Definition |
|---|---|
| **singular value decomposition (SVD)** | A = U Σ Vᵀ with orthonormal U and V and non-negative σ's on the diagonal of Σ; exists for every matrix |
| **singular values** | σ₁ ≥ σ₂ ≥ ... ≥ 0: how much A stretches along each pair of directions; the square roots of the eigenvalues of Aᵀ A |
| **rank-1 layer** | σᵢ **uᵢ vᵢ**ᵀ: an outer product, every row a multiple of the same row |
| **low-rank approximation** | the sum of the first k layers: the closest rank-k matrix to A (Eckart-Young) |
| **principal component** | a direction of maximal variance in centred data: a row of Vᵀ |
| **scores** | the coordinates of each data row along the principal components (X V) |
| **explained variance** | the variance along a component, σ² / (n − 1); its share of the total is read off a **scree plot** |
| **reconstruction error** | what's lost when a row is rebuilt from k components; large values flag unusual rows |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| singular values of [[3, 0], [4, 5]] | 6.708 and 2.236 (product 15 = det; condition number 3) |
| photo: energy kept by 1, 5, 20, 50 of 512 layers | 75.1%, 89.1%, 96.6%, 98.9% |
| photo: storage for 20 and 50 layers | 7.2% and 18.1% of the 307,200 numbers |
| penguins, four standardised measurements: PCA variances | 2.754, 0.773, 0.365, 0.108 (the eigenvalues of Lesson 7) |
| penguins: variance kept by 2 components | 88.2% (11.8% lost), and the species still separate |
| uncentred SVD of bill length and depth | the first direction just points at the mean |

<details>
<summary><strong>Optional deep dive: more about the SVD</strong></summary>

### How it's computed

Libraries first reduce A to a bidiagonal matrix with Householder reflections, then find the singular values with a QR-type iteration (LAPACK's `gesdd`, which NumPy calls). This is more accurate than forming Aᵀ A and taking eigenvalues, which squares the condition number.

### Truncated and randomized SVD

For big data you rarely need all singular values. `scipy.sparse.linalg.svds` and scikit-learn's `TruncatedSVD` / randomized PCA compute only the top k, working with sparse matrices too.

### The pseudo-inverse

A⁺ = V Σ⁺ Uᵀ, where Σ⁺ inverts the non-zero σ's. **x** = A⁺ **b** is the least-squares solution with the smallest length, which is what `np.linalg.lstsq` and `np.linalg.pinv` return, even for rank-deficient A (Lesson 6).

### Eckart-Young

Keeping the first k layers is optimal both for the sum of squared errors (the error is √(σ²ₖ₊₁ + ... )) and for the largest stretch of the error (σₖ₊₁).

### PCA's limits

PCA finds **linear** directions of **variance**. It can miss curved structure (t-SNE, UMAP, autoencoders) and can rank a noisy, high-variance feature above a useful, low-variance one. Directions that separate known classes come from supervised methods such as linear discriminant analysis.

</details>

## Summary

- **Every matrix** has an SVD, **A = U Σ Vᵀ**: rotate, stretch by the singular values, rotate. A **vᵢ** = σᵢ **uᵢ**.
- The **v**'s are eigenvectors of Aᵀ A and σ² its eigenvalues. `np.linalg.svd` returns U, s and **Vt** (directions as rows); use `full_matrices=False`.
- A is a sum of **rank-1 layers** σᵢ **uᵢ vᵢ**ᵀ; the first k form the **best rank-k approximation**. Photos compress well; noise doesn't.
- **PCA = SVD of the centred (usually standardised) data**: rows of Vᵀ are the principal directions, σ²/(n − 1) the variances, U Σ the scores.
- Two components keep 88% of the penguins' variance; for the wines, two components classify the cultivars as well as all 13 measurements.

## Further reading

- G. Strang, [*Introduction to Linear Algebra*](https://math.mit.edu/~gs/linearalgebra/), chapter 7: the singular value decomposition.
- S. L. Brunton and J. N. Kutz, [*Data-Driven Science and Engineering*](https://databookuw.com/) (2nd ed., 2022), chapter 1: SVD, image compression and PCA.
- G. James, D. Witten, T. Hastie and R. Tibshirani, [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free PDF), section 12.2: principal components analysis.
- J. Shlens (2014), [*A Tutorial on Principal Component Analysis*](https://arxiv.org/abs/1404.1100), arXiv:1404.1100.
- Data: Grace Hopper portrait (public-domain US Navy photo, bundled with Matplotlib); Palmer Penguins (Gorman, Williams and Fraser, 2014) via seaborn; wine recognition data (Forina et al., UCI) bundled with scikit-learn. The ratings table in exercise 2 is made up.

## Navigation

← Previous: [M02-07 Eigenvalues and eigenvectors](../07-eigenvalues-eigenvectors/) · Next: [M02-09 Linear algebra in NumPy: performance and pitfalls](../09-linear-algebra-in-numpy/) →
