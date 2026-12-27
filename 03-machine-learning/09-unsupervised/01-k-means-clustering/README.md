# k-means Clustering

*M09 Unsupervised Learning · Part 3: Machine Learning · Lesson 1 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/01-k-means-clustering/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/01-k-means-clustering/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/01-k-means-clustering/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/01-k-means-clustering/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • build k-means **from scratch**: join the nearest centre, move the centre<br>• avoid bad starts with k-means++ and several runs<br>• see how **scaling** decides what "similar" means<br>• choose $k$ with elbow, silhouette and stability, without pretending there's one truth<br>• describe clusters so that people can use them<br>• recognise data on which k-means fails |
| **Before you start** | [M02-02 Distances](../../../01-math/02-linear-algebra/02-dot-product-norms-angles/), [M06-04 Scaling](../../../02-data-science/06-feature-engineering/04-scaling-and-data-leakage/), [M08-04 k-nearest neighbours](../../08-supervised/04-k-nearest-neighbours/) |
| **Time** | about 50 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [Palmer penguins](https://allisonhorst.github.io/palmerpenguins/) (342 birds, four measurements, labels hidden), and a photo of a flower that comes with scikit-learn. Without internet, a simulated stand-in for the penguins, and the notebooks say so |

## The picture

![Four scatter plots of penguin bills. Three centres start next to each other and move apart; after eight moves, each sits in the middle of its own coloured group.](images/four-steps-of-k-means.png)

*k-means at work: three centres start side by side. Points join the nearest centre, the centres move to the middle of their points, and so on until nothing changes.*

## Why it matters

Labels are expensive, and often nobody knows them. Which kinds of customers do we have? Which sensors behave alike? Which documents belong together? **Clustering** proposes groups without being given an answer. k-means is the first method to try: it is simple, and fast enough for millions of rows.

It's also the method that is most easily over-interpreted. It returns $k$ groups for any data, even pure noise.

## Intuition

A city wants to place three ice-cream vans in a large park. First they stop anywhere. Every visitor walks to the nearest van. Then each van drives to the middle of its own crowd. Now some visitors have a shorter way to another van and change over, so the vans move again. After a few rounds nobody changes any more.

If all vans start at the same gate, two of them may stay there for ever and share one crowd. So start far apart, or try several times.

```mermaid
flowchart LR
    A["choose k starting<br/>centres"] --> B["join: each point goes<br/>to its nearest centre"]
    B --> C["move: each centre goes to<br/>the mean of its points"]
    C --> D{"did anything<br/>change?"}
    D -- yes --> B
    D -- no --> E["done"]
```

## Definition and formula

k-means looks for centres $c_1, \dots, c_k$ that make the **inertia** small:

$$\text{inertia} = \sum_{i=1}^{n} \min_{j} \lVert x_i - c_j \rVert^2$$

The **silhouette** of a point compares its mean distance $a$ to its own cluster with its mean distance $b$ to the nearest other cluster:

$$s = \frac{b - a}{\max(a, b)}$$

| Value | Meaning |
|---|---|
| $s$ near 1 | well inside its cluster |
| $s$ near 0 | on the border |
| $s$ below 0 | closer to another cluster |

The **adjusted Rand index** (ARI) compares two groupings: 1 = identical, about 0 = no better than chance.

## Results from the lesson

| Topic | Finding |
|---|---|
| random starts | on eight clear groups, only 32% of random starts find the best solution; k-means++ 97% |
| scaling | agreement with the species: 0.32 on raw numbers, 0.79 when standardised |
| number of clusters | the silhouette prefers 2 (0.53), three clusters match the three species, and **six** match species × sex (ARI 0.75) |
| stability | highest at 2, with a second peak at 5 and 6 |
| failures | half-moons (ARI 0.27), one large and two small groups (0.08), long stripes (0.28) |
| pure noise | silhouette about 0.4, the same as four clusters of penguins |
| a photo | 8 colours instead of 62,941: 3 bits per pixel instead of 24 |

![The flower photo four times: the original with 62,941 colours, and versions with 2, 4 and 8 colours. With 8 colours it already looks close to the original.](images/flower-with-few-colours.png)

*Each pixel gets the colour of its cluster centre. k-means chooses the palette. (Photo: vultilion, Flickr, CC BY 2.0.)*

## The playground

| Section | What you do |
|---|---|
| Join, move, repeat | follow the centres half a step at a time (works without a kernel) |
| Penguins in 3D | rotate the clusters and change $k$ (works without a kernel) |
| Lucky and unlucky starts | go through 12 starts and find the traps (works without a kernel) |
| Paint the flower | rotate a photo's colours in 3D and choose the palette (works without a kernel) |
| Silhouettes | judge every single penguin |
| **k-means on your own clouds, live** | press ▶, half a step at a time: join, move, join, move |
| Quiz: groups without names | seven questions |

## Exercises

1. One round by hand, with six customers.
2. The whole algorithm, including empty clusters.
3. One silhouette by hand.
4. Grams or kilograms? The unit changes the clusters.
5. Is anything there? Compare with shuffled data.
6. Challenge: sixteen colours that beat a fixed palette of 64.

## Choosing at a glance

| If... | Then |
|---|---|
| round groups of similar size, or you need $k$ typical examples | k-means |
| millions of rows | `MiniBatchKMeans` |
| groups of any shape, and outliers | DBSCAN (M09-02) |
| groups inside groups | hierarchical clustering (M09-02) |
| overlapping groups, or different sizes | Gaussian mixtures (M09-03) |
| you do have labels | supervised learning (M08) |

<details>
<summary><b>Deep dive: why k-means always stops, but not always at the best place</b></summary>

**Join** can't raise the inertia: each point takes the smallest of its $k$ distances. **Move** can't raise it either. For the points of one cluster, the sum of squares around any position $c$ is

$$\sum_i \lVert x_i - c \rVert^2 = \sum_i \lVert x_i - \bar{x} \rVert^2 + m\,\lVert \bar{x} - c \rVert^2$$

with $m$ points and their mean $\bar{x}$. The second part is smallest, namely 0, for $c = \bar{x}$.

So the inertia falls with every round, or stays the same. There are only finitely many ways to divide $n$ points into $k$ groups, and none can come back once the inertia has fallen below it. Hence the algorithm stops.

But it stops at the first arrangement that neither half step can improve: a **local** minimum. Finding the global one is NP-hard in general, so nobody knows a fast method that always succeeds. k-means++ comes with a guarantee, though: on average, its inertia is at most $8(\ln k + 2)$ times the best possible one. In practice, it's usually much closer.

</details>

## Summary

- k-means repeats two steps, joining and moving, and minimises the inertia.
- Use k-means++ and several starts; a single random start often gets stuck.
- Standardise, or choose the scales on purpose.
- There isn't one right $k$. The penguins had sensible answers at 2, 3 and 6.
- It finds round groups of similar size, and "finds" groups in noise too. Compare with shuffled data before you believe them.

## Data and citation

- Horst, A. M., Hill, A. P., & Gorman, K. B. (2020). [palmerpenguins: Palmer Archipelago (Antarctica) penguin data](https://allisonhorst.github.io/palmerpenguins/). CC0.
- `flower.jpg`, bundled with scikit-learn: photo by vultilion (Flickr), CC BY 2.0. The versions with fewer colours are derived from it.

## Further reading

- Stuart Lloyd (1982), Least squares quantization in PCM, *IEEE Transactions on Information Theory* 28(2), 129-137.
- David Arthur and Sergei Vassilvitskii (2007), k-means++: the advantages of careful seeding, *Proceedings of SODA 2007*, 1027-1035.
- Peter Rousseeuw (1987), Silhouettes: a graphical aid to the interpretation and validation of cluster analysis, *Journal of Computational and Applied Mathematics* 20, 53-65.
- scikit-learn, [Selecting the number of clusters with silhouette analysis](https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html).
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., section 12.4 (free online).

## Navigation

← Previous module: [M08 Supervised Learning](../../08-supervised/) · ↑ [M09 Unsupervised Learning](../) · Next: [M09-02 Hierarchical clustering and DBSCAN](../02-hierarchical-clustering-dbscan/) →
