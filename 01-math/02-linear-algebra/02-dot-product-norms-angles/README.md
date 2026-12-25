# Dot product, norms, angles, cosine similarity

*M02 Linear Algebra · Part 1: Math · Lesson 2 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/02-dot-product-norms-angles/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/02-dot-product-norms-angles/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/02-dot-product-norms-angles/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/02-dot-product-norms-angles/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • measure a vector's length with the **L2** and **L1 norms**, and make **unit vectors**<br>• measure the **distance** between data points, and see why scaling matters<br>• compute the **dot product** numerically and read it geometrically (angle, projection)<br>• compute the **angle** between vectors and their **cosine similarity**<br>• connect cosine similarity with **correlation**, recommenders and embeddings |
| **Before you start** | [Lesson 1: Vectors](../01-vectors/), [M01-07 Covariance and correlation](../../01-statistics/07-covariance-correlation/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The penguins data downloads in a second (with an offline fallback); the digit images ship with scikit-learn; the movie ratings are a small made-up table in the notebook |

## The picture

![Left: all vectors of length 1 form a circle for the L2 norm and a diamond for the L1 norm. Right: the way to (3, 4) is 5 long in a straight line and 7 along the streets.](images/circle-and-diamond.png)

*Two ways to measure length: as the crow flies (5) or along city blocks (7). The diamond comes back when you meet the lasso.*

## Why it matters

"How similar are these two things?" is one of the most common questions in data science: which customers resemble each other, which documents answer a question, which products to recommend. Once things are vectors, the answer is a dot product, a norm or an angle. Semantic search and retrieval-augmented generation rank texts by the cosine similarity of their embeddings; every linear model and neuron computes a dot product; k-nearest neighbours and k-means run on distances.

## Intuition

```
  u = (3, 4)      ‖u‖  = √(3² + 4²) = 5        (L2: straight line)
                  ‖u‖₁ = 3 + 4 = 7             (L1: city blocks)

  u · v = u₁v₁ + u₂v₂ + ...  =  ‖u‖ ‖v‖ cos θ
        > 0: angle < 90°     = 0: perpendicular     < 0: angle > 90°

  cosine similarity = u · v / (‖u‖ ‖v‖)       compares directions, ignores lengths
  correlation       = cosine similarity of the centred vectors
```

**Taste, not volume:** Dev rates everything lower than Ana but likes the same movies: their cosine similarity is the highest in the table (0.988), while the Euclidean distance puts Ben closer to Ana.

## Definitions

| Term | Definition |
|---|---|
| **norm (L2)** | the length of a vector: √(v₁² + ... + vₙ²) |
| **L1 norm** | the sum of the absolute values of the components ("Manhattan" length) |
| **p-norm, max norm** | (\|v₁\|ᵖ + ... + \|vₙ\|ᵖ)^(1/p); as p grows it becomes the largest \|component\| (L∞) |
| **unit vector** | a vector of length 1; **v** / ‖**v**‖ is the unit vector in **v**'s direction |
| **distance** | the norm of the difference of two vectors, ‖**u** − **v**‖ |
| **dot product** | **u** · **v** = u₁v₁ + ... + uₙvₙ = ‖**u**‖ ‖**v**‖ cos θ |
| **orthogonal (perpendicular)** | at 90° to each other: dot product 0 |
| **projection** | the "shadow" of one vector on the line of another; its signed length is **u** · **v** / ‖**v**‖ |
| **cosine similarity** | **u** · **v** / (‖**u**‖ ‖**v**‖), between −1 and 1 |
| **nearest neighbour** | the data point at the smallest distance from a given point |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| ‖(3, 4)‖, ‖(3, 4)‖₁ | 5, 7 |
| (3, 4) · (4, −1); the angle between them | 8; 67.2° |
| distance between the first two penguins: raw / standardised | 50.3 (98.9% from body mass) / 0.75 SDs |
| same-species nearest neighbour: raw / standardised measurements | 87.1% / 98.2% |
| movie ratings: cosine Ana-Dev vs Ana-Ben; distance Ana-Dev vs Ana-Ben | 0.988 vs 0.964; 3.00 vs 2.00 |
| centred cosine (= correlation) Ana-Eli | −0.69 |
| most similar average digit images | 1 and 8 (0.933); least: 3 and 4 (0.696) |

<details>
<summary><strong>Optional deep dive: why the two dot-product formulas agree</strong></summary>

### The law of cosines

For a triangle with sides **u**, **v** and **u** − **v**: ‖**u** − **v**‖² = ‖**u**‖² + ‖**v**‖² − 2‖**u**‖‖**v**‖ cos θ. Expanding the left side component by component gives ‖**u**‖² + ‖**v**‖² − 2 **u** · **v**. Comparing the two: **u** · **v** = ‖**u**‖‖**v**‖ cos θ.

### Cauchy-Schwarz

|**u** · **v**| ≤ ‖**u**‖ ‖**v**‖, which is why the cosine similarity always lies between −1 and 1. It is also why a correlation can't exceed 1 in absolute value.

### Norms

A norm must be positive for non-zero vectors, scale with |c| (‖c**v**‖ = |c| ‖**v**‖) and satisfy the **triangle inequality** ‖**u** + **v**‖ ≤ ‖**u**‖ + ‖**v**‖. The p-norms are norms for p ≥ 1; for p < 1 the triangle inequality fails.

### Distances from dot products

‖**u** − **v**‖² = ‖**u**‖² + ‖**v**‖² − 2 **u** · **v**: for unit vectors, squared distance = 2 − 2 × cosine similarity, so ranking by distance and by cosine gives the same order. Vector databases use this to search embeddings quickly.

</details>

## Summary

- **Norms** measure length: L2 (straight line), L1 (city blocks), max (largest component). Dividing by the norm gives a **unit vector**.
- **Distance** = norm of the difference. Standardise features with different units first.
- The **dot product** is a sum of products and equals ‖**u**‖ ‖**v**‖ cos θ: its sign tells whether two vectors point the same way, at right angles or opposite ways.
- **Cosine similarity** compares directions only; **after centring it is the correlation**.
- These three tools power nearest neighbours, recommenders, semantic search and every linear model.

## Further reading

- G. Sanderson (3Blue1Brown), [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra), chapter 9: "Dot products and duality".
- S. Boyd and L. Vandenberghe (2018), [*Introduction to Applied Linear Algebra*](https://web.stanford.edu/~boyd/vmls/) (free PDF), chapter 3: norm, distance, angle, and their uses (nearest neighbours, clustering).
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/) (free PDF), sections 3.1-3.4: norms, inner products, lengths and angles.
- J. Leskovec, A. Rajaraman and J. D. Ullman, [*Mining of Massive Datasets*](http://www.mmds.org/) (free), chapter 9: recommendation systems and cosine similarity.
- Data: Palmer Penguins (Gorman, Williams and Fraser, 2014; CC0) via seaborn; handwritten digits from the UCI repository via scikit-learn's `load_digits`; the movie ratings are made up.

## Navigation

← Previous: [M02-01 Vectors](../01-vectors/) · Next: [M02-03 Matrices and matrix multiplication](../03-matrices-matrix-multiplication/) →
