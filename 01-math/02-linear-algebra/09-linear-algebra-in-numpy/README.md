# Linear algebra in NumPy: performance and pitfalls

*M02 Linear Algebra · Part 1: Math · Lesson 9 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/09-linear-algebra-in-numpy/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/09-linear-algebra-in-numpy/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/09-linear-algebra-in-numpy/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/09-linear-algebra-in-numpy/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell `*` from `@`, and 1D arrays from row and column vectors<br>• predict **broadcasting**, and catch the silent shape bugs it causes<br>• **vectorise** Python loops and measure the speed-up<br>• choose `solve` / `lstsq` over `inv`, and read the condition number as "digits lost"<br>• avoid the classic **floating-point** traps: `==` on floats, cancellation, overflow, summation drift |
| **Before you start** | the first eight lessons of this module, especially [Lesson 3: Matrices](../03-matrices-matrix-multiplication/) and [Lesson 5: Determinant, inverse, rank](../05-determinant-inverse-rank/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU and no downloads (synthetic matrices; the challenge's digits ship with scikit-learn). Timings depend on your computer |

## The picture

![Bar chart on a log scale of the time for the same 200 × 200 distances: 621 ms with Python loops, 5.9 ms with broadcasting, 0.5 ms with a matrix product.](images/loops-against-numpy.png)

*The same result three ways. Rewriting the loop as a matrix product made it over 1,000 times faster on the computer that drew this chart.*

## Why it matters

All of machine learning ends up as array arithmetic, and most bugs in ML code are shape bugs that don't crash: a broadcast that silently builds an n × n table, a `*` that should have been `@`, a slice that changes the caller's data. Speed matters too: the same distance computation can take seconds in Python loops and a millisecond as one matrix product. And because computers round, two formulas that are equal on paper can give a perfect answer and garbage. This lesson collects the habits that keep NumPy code fast and correct.

## Intuition

```
  A * B   entry by entry            A @ B   matrix product            (3,).T is still (3,)

  broadcasting: compare shapes from the right; sizes must be equal or 1
      (4, 3) + (3,)  -> (4, 3)        (4, 3) + (4,)  -> error        (5,) - (5, 1)  -> (5, 5)  !

  ||a - b||² = ||a||² + ||b||² - 2 a·b     ->  all pairwise distances from one matrix product

  digits lost ≈ log10(condition number)      solve > inv          lstsq on A  >  anything on AᵀA
```

**The silent bug:** subtracting a column of predictions, shape (100, 1), from a 1D target, shape (100,), gives a 100 × 100 array and a mean squared error about 20 times too big, without any error message.

## Definitions

| Term | Definition |
|---|---|
| **broadcasting** | NumPy's rule for combining arrays of different shapes by stretching size-1 dimensions |
| **vectorisation** | replacing Python loops with whole-array operations that run in compiled code |
| **BLAS** | the optimised linear-algebra library behind `@`, `solve` and friends; uses all processor cores |
| **condition number** | how much a matrix can magnify relative errors; about log₁₀ of it is the number of digits you can lose |
| **machine epsilon** | the relative spacing of floating-point numbers: 2.2 × 10⁻¹⁶ for float64, 1.2 × 10⁻⁷ for float32 |
| **catastrophic cancellation** | the loss of significant digits when subtracting two nearly equal large numbers |
| **overflow** | a result too large for its type: integers wrap around, floats become `inf` |
| **view** | an array that shares memory with another (from slicing); changing one changes both |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| 200 × 200 pairwise distances: loops vs NumPy | NumPy is hundreds to thousands of times faster (machine-dependent) |
| Hilbert 12 × 12: error of `solve` vs `inv` | 0.28 vs 5.7 (condition number 1.6 × 10¹⁶: no digits left) |
| shortcut variance of data around 10⁸ and 10⁹ | 2.0 and a negative value, instead of 0.95 |
| 50,000² in int32 | −1,794,967,296 (overflow) |
| float32: 100,000,000 + 1 | 100,000,000 |
| naive softmax of (1000, 1001, 1002) | `nan`; the shifted version gives 0.09, 0.24, 0.67 |

<details>
<summary><strong>Optional deep dive: what's under the hood</strong></summary>

### Why NumPy is fast

An array is one block of memory holding numbers of a single type. Operations loop over it in compiled C, without Python's per-element overhead (type checks, object creation). Matrix products go further: BLAS libraries (OpenBLAS, MKL, Accelerate) split the work into cache-sized blocks, use SIMD vector instructions and run on all cores, reaching tens to hundreds of billions of operations per second.

### Memory layout

NumPy arrays are row-major ("C order") by default: a row's entries sit next to each other. Operations that walk along rows are cache-friendly; `np.ascontiguousarray` and `order="F"` control the layout when it matters.

### IEEE 754

float64 has 1 sign bit, 11 exponent bits and 52 fraction bits; float32 has 8 and 23. The spacing between neighbouring numbers is proportional to their size (playground section 6), so relative precision is constant but absolute precision is not.

### Stable algorithms

Two-pass or Welford's algorithm for variance, pairwise (or Kahan) summation, the shifted log-sum-exp, QR or SVD for least squares: each avoids subtracting huge, nearly equal numbers. Numerical analysis is the field that designs and studies them.

### Beyond NumPy

The same ideas carry over to PyTorch and JAX tensors, which add GPUs, automatic differentiation and lower precisions (float16, bfloat16, int8). The broadcasting rules are identical.

</details>

## Summary

- **`@` for matrix products, `*` entry by entry.** 1D arrays have no orientation; reshape when you need a column.
- **Broadcasting** compares shapes from the right. Beware **(n,) with (n, 1) → (n, n)**: check and assert shapes.
- **Vectorise**, preferably into `@`; watch the size of intermediate arrays.
- **`solve` and `lstsq`, never `inv`**; ill-conditioned problems lose about log₁₀(condition number) digits.
- **Floats:** compare with `np.isclose`, centre before squaring, use int64 for big counts, shift before `exp`, and prefer NumPy's reductions to running totals. **Slices are views**: `.copy()` when needed.

## Further reading

- J. VanderPlas (2016), [*Python Data Science Handbook*](https://jakevdp.github.io/PythonDataScienceHandbook/), chapter 2: introduction to NumPy (broadcasting, vectorisation).
- NumPy documentation: [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) and [Copies and views](https://numpy.org/doc/stable/user/basics.copies.html).
- D. Goldberg (1991), "What every computer scientist should know about floating-point arithmetic", *ACM Computing Surveys* 23(1).
- N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM.
- Data: synthetic matrices; handwritten digits (UCI optical recognition of handwritten digits) bundled with scikit-learn.

## Navigation

← Previous: [M02-08 SVD and PCA](../08-svd-and-pca/) · Next module: [M03 Calculus & Optimization](../../03-calculus/) →
