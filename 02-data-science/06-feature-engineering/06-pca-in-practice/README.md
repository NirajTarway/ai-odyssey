# Dimensionality reduction with PCA in practice

*M06 Feature Engineering · Part 2: Data Science · Lesson 6 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/06-pca-in-practice/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/06-pca-in-practice/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/06-pca-in-practice/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/02-data-science/06-feature-engineering/06-pca-in-practice/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • **scale first**, and recognise what unscaled PCA does<br>• read a **scree plot** and choose the number of components<br>• interpret **loadings** and a **biplot**<br>• use PCA **inside a pipeline** before a model, and measure what it buys<br>• recognise when PCA **hurts** |
| **Before you start** | [M02-08 SVD and PCA](../../../01-math/02-linear-algebra/08-svd-and-pca/), [M06-04 Feature scaling revisited and data leakage](../04-scaling-and-data-leakage/) and [M06-05 Feature selection](../05-feature-selection/) |
| **Time** | about 70 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Wine](https://doi.org/10.24432/C5PC7J) (178 wines, 13 measurements, 3 cultivars) and [handwritten digits](https://doi.org/10.24432/C50P49) (1,797 images, 8 × 8 pixels), both bundled with scikit-learn (CC BY 4.0) |

## The picture

![Scree plot of the wine data: the first component explains 36% of the variance, the second 19%, and the cumulative line flattens after a few more.](images/scree-plot.png)

*13 measurements, but the first few directions carry most of the information. How many would you keep?*

## Why it matters

Many data sets have overlapping columns: chemical measurements that move together, pixels that are nearly always blank. PCA replaces them with a few uncorrelated components that keep most of the variance, for pictures, faster models and less noise. Its decisions (scale or not, how many components, what they mean) decide whether it helps or quietly throws away what you need.

## Intuition

PCA turns the data so that the first new axis points along the greatest spread, the second along the greatest remaining spread at right angles, and so on. Keeping the first few axes is the best straight-line summary of the data, in the sense of the smallest rebuilding error. But "most spread" is all it looks for: it doesn't know about the target, and with unscaled columns, "most spread" just means "biggest units".

## Results from the lesson

| Topic | Finding |
|---|---|
| scaling | wine, raw: PC1 carries 99.8% of the variance and is proline alone; standardised: 36.2%, 19.2%, 11.1% |
| how many | wine: 5 / 8 / 10 components for 80 / 90 / 95%; 3 with eigenvalue > 1; digits: 13 / 21 / 29 / 41 for 80 / 90 / 95 / 99% |
| loadings | PC1 = phenols, flavanoids, OD280 vs nonflavanoid phenols, malic acid, alkalinity; PC2 = colour intensity, alcohol, proline |
| PCA before a model | wine: 2 components 0.961 (logistic) / 0.966 (nearest neighbours), all 13: 0.983 / 0.961; digits, 5 nearest neighbours: 10 components 0.975, 20 components 0.983, all 64 0.986 |
| rebuilding digits | blurred at 2 components, readable at 10, close to the original at 20 |
| the trap | a class that lives in the small direction: 1 component 0.540, 2 components 0.962 |

## The playground

| Section | What you do |
|---|---|
| Three components in 3D | rotate wine (standardised or raw) and digits on their first three components (works without a kernel) |
| How many components? | slide the number of components and watch ten digits rebuild, with the share of variance kept (works without a kernel) |
| What's in a component? | the loadings of wine's first five components (works without a kernel) |
| Components and accuracy | accuracy against the number of components, for each data set, scaling and model |
| The low-variance trap | change how the variance is split and see when PC1 alone is enough |

## Exercises

1. Compare PC1's share with and without scaling, and find the raw PC1's column.
2. Find how many components keep 90% of the digit variance, two ways.
3. Read PC2's loadings and choose its story.
4. Find the fewest components a nearest-neighbours model needs on the digits.
5. Show that the rebuilding error equals the variance in the dropped components.
6. Challenge: a wine pipeline with at most 3 components and accuracy ≥ 0.97.

<details>
<summary><b>Deep dive: why the rebuilding error equals the dropped variance</b></summary>

Each centred row x can be written exactly as a sum over all components: x = s₁v₁ + s₂v₂ + ... + s₆₄v₆₄, where vₖ are the component directions (unit length, at right angles to each other) and sₖ the row's scores. Keeping the first 10 rebuilds x̂ = s₁v₁ + ... + s₁₀v₁₀, so the error is x − x̂ = s₁₁v₁₁ + ... + s₆₄v₆₄. Because the directions are at right angles, the squared length of a sum is the sum of the squared lengths (Pythagoras): |x − x̂|² = s₁₁² + ... + s₆₄². Summed over all rows, Σ sₖ² is (n − 1) times the variance of component k. So the total squared error is exactly the variance carried by components 11 to 64, and dividing by the total variance gives `1 - explained_variance_ratio_[:10].sum()`, which is exercise 5's result. The same argument shows that no other 10 straight-line directions can do better: the components are chosen to put as much variance as possible into the first ones.

</details>

## Summary

- **Scale first** when units differ; don't when they share a unit and their sizes matter (pixels).
- The **scree plot** and rules of thumb give a range; for a model, **cross-validate** the number of components.
- **Loadings** show what each component mixes; signs are arbitrary, patterns aren't.
- PCA belongs **inside the pipeline**; it can shrink data a lot at little cost (digits: 20 of 64) and gives clear pictures (wine: 2 of 13).
- PCA ignores the target: a small direction can be the one that matters.

## Data and citation

- Aeberhard, S., & Forina, M. (1992). [Wine](https://doi.org/10.24432/C5PC7J) [Dataset]. UCI Machine Learning Repository, CC BY 4.0; bundled with scikit-learn as `load_wine`.
- Alpaydin, E., & Kaynak, C. (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) [Dataset]. UCI Machine Learning Repository, CC BY 4.0; the 8 × 8 version is bundled with scikit-learn as `load_digits`.

## Further reading

- scikit-learn user guide, [Principal component analysis](https://scikit-learn.org/stable/modules/decomposition.html#pca).
- Ian T. Jolliffe and Jorge Cadima (2016), "Principal component analysis: a review and recent developments", *Philosophical Transactions of the Royal Society A* 374: 20150202 (open access).
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani, [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free PDF), the sections on principal components regression and on PCA in the unsupervised learning chapter.

## Navigation

← Previous: [M06-05 Feature selection](../05-feature-selection/) · ↑ [M06 Feature Engineering](../) · Next: [Part 2 capstone](../../capstone/) →
