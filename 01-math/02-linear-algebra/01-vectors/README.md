# Vectors

*M02 Linear Algebra · Part 1: Math · Lesson 1 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/01-vectors/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/01-vectors/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/01-vectors/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/02-linear-algebra/01-vectors/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see a vector as an **arrow** and as a **list of numbers**<br>• **add** vectors (tip to tail), **subtract** them and **scale** them<br>• build **linear combinations** and recognise when two vectors **span** the plane<br>• treat each row of a dataset as a vector, and compute **mean** and **difference** vectors<br>• explain why **units** matter when components measure different things |
| **Before you start** | [M00 NumPy essentials](../../../00-foundations/00-python/04-numpy-essentials/), [M01-02 Mean](../../01-statistics/02-mean-median-mode/), [M01-06 z-scores](../../01-statistics/06-percentiles-box-plots-z-scores/) |
| **Time** | about 130 minutes (lesson 45, playground 40, exercises 45) |
| **Compute** | any laptop or free Google Colab, no GPU. The penguins data downloads in a second, with an offline fallback; the challenge's wine data ships with scikit-learn |

## The picture

![Vectors v = (3, 2) and w = (−1, 2) drawn from the origin, and v − w drawn as an arrow from the tip of w to the tip of v.](images/subtracting-vectors.png)

*The difference v − w is the arrow that leads from w to v. Distances between data points start here.*

## Why it matters

Machine learning works on lists of numbers: a row of a table, the pixels of an image, the meaning of a word (an embedding), the weights of a model. Linear algebra is the maths of those lists. Vectors are its first building block: once each penguin, house or customer is a vector, comparing them, averaging them and moving between them become simple arithmetic.

## Intuition

```
  v = (3, 2)     an arrow: 3 right, 2 up        a list: [3, 2]
  w = (-1, 2)

  v + w = (2, 4)      tip to tail: walk v, then w
  2v    = (6, 4)      same direction, twice as long
  v - w = (4, 0)      the arrow from w's tip to v's tip

  a penguin = (bill length, bill depth, flipper length, body mass) = (39.1, 18.7, 181, 3750)
```

**One arrow summarises a comparison:** the average Gentoo minus the average Adelie is (+8.7 mm, −3.4 mm, +27.2 mm, +1,375 g).

## Definitions

| Term | Definition |
|---|---|
| **vector** | an ordered list of numbers; also an arrow from the origin to the point with those coordinates |
| **component** | one number of a vector (v₁ is the first component of **v**) |
| **dimension** | the number of components |
| **scalar** | a single number, as opposed to a vector |
| **vector addition** | adding component by component: (v₁ + w₁, v₂ + w₂, ...) |
| **scalar multiplication** | multiplying every component by the same number: c**v** = (c v₁, c v₂, ...) |
| **zero vector** | the vector with every component 0 |
| **linear combination** | a sum of scaled vectors, a**v** + b**w** + ... |
| **span** | all the vectors reachable by linear combinations of a given set |
| **mean vector** | the component-by-component average of many vectors |
| **standardising** | dividing each component by its own standard deviation (after subtracting its mean), to put components on comparable scales |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| (3, 2) + (−1, 2) | (2, 4) |
| 1 (3, 2) + 2 (−1, 2) | (1, 6) |
| mean Adelie / Chinstrap / Gentoo (bill length, bill depth, flipper, mass) | (38.8, 18.3, 190.0, 3700.7) / (48.8, 18.4, 195.8, 3733.1) / (47.5, 15.0, 217.2, 5076.0) |
| Gentoo − Adelie, raw units | (+8.7 mm, −3.4 mm, +27.2 mm, +1,375 g) |
| Gentoo − Adelie, in standard deviations | (+1.6, −1.7, +1.9, +1.7) |
| `[3, 2] + [-1, 2]` in plain Python | `[3, 2, -1, 2]`: lists are joined, not added |

<details>
<summary><strong>Optional deep dive: the rules of vector arithmetic</strong></summary>

### Vector spaces

Vectors of the same dimension, with addition and scalar multiplication, obey a short list of rules: **u** + **v** = **v** + **u**; (**u** + **v**) + **w** = **u** + (**v** + **w**); **v** + **0** = **v**; **v** + (−**v**) = **0**; c(**u** + **v**) = c**u** + c**v**; (c + d)**v** = c**v** + d**v**; c(d**v**) = (cd)**v**; 1**v** = **v**. Any collection of objects that obeys them is a **vector space**: lists of numbers, but also functions, polynomials or images. Everything in this module works in any vector space.

### Span and linear independence

The span of **v** and **w** is the set of all a**v** + b**w**. If neither is a multiple of the other, they are **linearly independent** and span a plane; if one is a multiple of the other, they span only a line. In n dimensions, n independent vectors span everything: they form a **basis**, and the components of a vector are just its coefficients in the standard basis (1, 0, ...), (0, 1, ...), ...

### Points on a line

**p**(t) = (1 − t)**a** + t**b** = **a** + t(**b** − **a**) traces the line through **a** and **b**: t between 0 and 1 gives the segment between them (interpolation); other t extrapolate. The weights (1 − t) and t add up to 1: such a combination is called **affine**, and the mean of n vectors is the affine combination with every weight 1/n.

</details>

## Summary

- A **vector** is an ordered list of numbers and an arrow; its length as a list is its **dimension**.
- **Add** component by component (tip to tail); **scale** every component by the same number; **v** − **w** points from **w** to **v**.
- **Linear combinations** a**v** + b**w** build new vectors; two vectors in different directions **span** the plane, parallel ones only a line.
- **Rows of a dataset are vectors**: the **mean vector** averages them, **difference vectors** compare groups in all features at once.
- **Units matter**: standardise components that measure different things before treating them alike.

## Further reading

- G. Sanderson (3Blue1Brown), [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra), chapters 1-2 (videos: vectors, linear combinations, span).
- G. Strang (2016), *Introduction to Linear Algebra*, 5th edition, Wellesley-Cambridge Press, chapter 1; and the free [MIT 18.06 lectures](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/).
- S. Boyd and L. Vandenberghe (2018), [*Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares*](https://web.stanford.edu/~boyd/vmls/), Cambridge University Press (free PDF), chapter 1.
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/), Cambridge University Press (free PDF), chapter 2.
- Data: K. B. Gorman, T. D. Williams and W. R. Fraser (2014), Palmer Penguins ([palmerpenguins](https://allisonhorst.github.io/palmerpenguins/), CC0), via seaborn; wine data: UCI Machine Learning Repository, via scikit-learn's `load_wine`.

## Navigation

← Previous: [M01-29 Intro to Bayesian inference](../../01-statistics/29-intro-bayesian-inference/) · Next: [M02-02 Dot product, norms, angles, cosine similarity](../02-dot-product-norms-angles/) →
