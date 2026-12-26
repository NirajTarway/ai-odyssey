# PCA, t-SNE and UMAP

*M09 Unsupervised Learning · Part 3: Machine Learning · Lesson 4 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/04-pca-t-sne-umap/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/04-pca-t-sne-umap/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/04-pca-t-sne-umap/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/04-pca-t-sne-umap/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • reduce many columns to two or three<br>• explain how **t-SNE** and **UMAP** differ from **PCA**<br>• choose the **perplexity** and `n_neighbors`<br>• measure how good a map is (**trustworthiness**)<br>• know what a map does **not** say: sizes, distances, number of groups<br>• cluster on a map, with care |
| **Before you start** | [M02-08 SVD and PCA](../../../01-math/02-linear-algebra/08-svd-and-pca/), [M08-04 nearest neighbours](../../08-supervised/04-k-nearest-neighbours/) |
| **Time** | about 60 minutes for the lesson, 75 for the exercises |
| **Compute** | any computer, or Colab (each notebook runs in 1 to 4 minutes) |
| **Data** | 1,797 handwritten digits (bundled with scikit-learn), and 3,000 images from [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). Without internet, simulated images replace the clothes, and the notebooks say so |

## The picture

![Two maps of 1,797 handwritten digits. In the PCA map the ten colours overlap in one cloud. In the t-SNE map each digit forms its own island.](images/shadow-and-map.png)

*The same 64 columns squeezed into two. PCA gives an honest but flat shadow; t-SNE keeps neighbours together, and the digits form islands.*

## Why it matters

Images, texts, genes and customers come with hundreds of columns. A flat map lets you see at a glance which cases are alike, where the hard cases are, and which labels look wrong. But these maps also lead careful people to false conclusions, because our eyes read them like a map of a country. They aren't one.

## Intuition

**PCA is a shadow.** Turn the cloud of points until its shadow is as wide as possible. All proportions are honest, but things that lie behind each other overlap.

**t-SNE and UMAP are seating plans.** Imagine a wedding with 1,797 guests. Everybody hands in a list of the people they'd like to sit next to. The planner moves the chairs until most wishes are met. In the end, friends sit together. But whether table 3 stands next to table 7 or at the other end of the hall says nothing about the guests.

## Definitions

| Word | Meaning |
|---|---|
| **dimensionality reduction** | replacing many columns by a few that keep what matters |
| **embedding** | the new, short list of coordinates for each row |
| **perplexity** (t-SNE) | the effective number of neighbours of each point; 5 to 50, default 30 |
| **`n_neighbors`, `min_dist`** (UMAP) | the size of the neighbourhood; how tightly points may be packed |
| **trustworthiness** | 0 to 1: are the neighbours on the map real neighbours? |

## Results from the lesson

| 1,797 digits, 64 pixels → 2 numbers | PCA | t-SNE | UMAP |
|---|---|---|---|
| trustworthiness | 0.83 | **0.99** | **0.99** |
| the 10 neighbours on the map name the digit correctly | 61% | **97%** | **98%** |
| the 10 true nearest neighbours that are kept | 12% | **58%** | |
| new points | yes | no | yes |
| back to the original columns | yes | no | approximately |

| Experiment with known truth | In the data | On the t-SNE map |
|---|---|---|
| spread of the wide group / the tight group | 5 | **1.0** |
| distance to the far group / to the near group | 5 | **1.0** |
| groups in pure noise (perplexity 2) | none | dozens of clumps |

![Top: PCA shows a tight and a wide group, two near groups and a far one, and a cloud of noise. Bottom: t-SNE shows two groups of equal size, three groups at equal distances, and many clumps in the noise.](images/three-ways-to-be-misled.png)

*The same data twice. PCA (top) keeps sizes and distances. t-SNE (bottom) shows clean groups, but their sizes, their distances and the clumps in the noise are inventions.*

![UMAP of 3,000 garments. Trousers and bags form their own islands, shoes share a coast, and pullovers, coats and shirts form one continent. On the right, the same map with small pictures.](images/map-of-clothes.png)

*3,000 garments from Fashion-MNIST, arranged by UMAP from pixels alone.*

## The playground

| Section | What you do |
|---|---|
| Three maps in 3D | turn PCA, t-SNE and UMAP side by side; change the neighbourhood (works without a kernel) |
| Watch t-SNE sort | see 400 digits find their islands, step by step (works without a kernel) |
| The hall of mirrors | known data, misleading maps: sizes, distances, noise (works without a kernel) |
| Who are my neighbours? | pick a digit, compare its neighbours in 64 dimensions and on the maps |
| A walk through the clothes | move over the Fashion-MNIST map and see what lives there |
| Quiz: reading maps | seven questions |

## Exercises

1. How many components? PCA fitted on training data only.
2. Effective neighbours: compute a perplexity.
3. Find the width of the bell: the heart of t-SNE.
4. How many neighbours survive on the map?
5. A headline to check.
6. Challenge: sort 1,797 digits without labels.

## Choosing at a glance

```mermaid
flowchart TD
    A["many columns"] --> B{"what for?"}
    B -- "input for a model,<br/>or axes with a meaning" --> P["PCA<br/>(fit on the training rows)"]
    B -- "a picture" --> C{"more than<br/>50 columns?"}
    C -- yes --> D["PCA to about 50 first"] --> E
    C -- no --> E{"new points later,<br/>or very many rows?"}
    E -- yes --> U["UMAP"]
    E -- no --> T["t-SNE or UMAP"]
    U --> V["repeat with other<br/>neighbourhoods and seeds"]
    T --> V
    V --> W["believe only what stays,<br/>then check it in the original data"]
    B -- "clustering" --> G["UMAP to 5-15 dimensions<br/>+ HDBSCAN, with checks"]
```

<details>
<summary><b>Deep dive: the t in t-SNE, and what UMAP does differently</b></summary>

**In the original space**, the probability that $i$ picks $j$ as a neighbour is

$$p_{j \mid i} = \frac{\exp(-\lVert x_i - x_j \rVert^2 / 2\sigma_i^2)}{\sum_{k \ne i} \exp(-\lVert x_i - x_k \rVert^2 / 2\sigma_i^2)}, \qquad p_{ij} = \frac{p_{j \mid i} + p_{i \mid j}}{2n}$$

where each $\sigma_i$ is chosen to give the wanted perplexity.

**On the map**, t-SNE uses a curve with heavier tails, the Student t-distribution with one degree of freedom:

$$q_{ij} = \frac{(1 + \lVert y_i - y_j \rVert^2)^{-1}}{\sum_{k \ne l} (1 + \lVert y_k - y_l \rVert^2)^{-1}}$$

Why? A ball in 64 dimensions has room for far more equally distant neighbours than a disc in 2. Without heavy tails, everybody would be squeezed into the middle (the **crowding problem**). With them, moderately distant points may move far apart on the map without a penalty.

**The goal** is the Kullback-Leibler divergence $\sum p_{ij} \ln(p_{ij}/q_{ij})$, minimised by gradient descent. Look at its shape: if $p_{ij}$ is large and $q_{ij}$ small (neighbours torn apart), the cost is high. If $p_{ij}$ is nearly 0, it hardly matters where the points are. That's why the map keeps neighbours and forgets distances.

**UMAP** builds a weighted graph of nearest neighbours instead, scaled so that each point is fully connected to its closest one. It minimises a cross-entropy between the graph and the map, and does it by sampling: a few attractions along edges, a few repulsions from random points. That avoids sums over all pairs and makes it fast. UMAP is sometimes said to preserve the global structure better than t-SNE. Much of that difference comes from the starting positions: with a good start (scikit-learn uses PCA), t-SNE does about as well (Kobak & Linderman, 2021).

</details>

## Summary

- PCA is linear, fast, reversible and honest about distances. For pictures it's often too flat.
- t-SNE and UMAP keep neighbourhoods and give up the rest.
- The size of the neighbourhood is the main setting. Try several, with several seeds.
- Don't interpret sizes, distances between islands, or axes. Don't count islands and call them types.
- A map is a machine for finding questions. Answer them in the original data.

## Data and citation

- Alpaydin, E., & Kaynak, C. (1998). [Optical recognition of handwritten digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). UCI Machine Learning Repository. CC BY 4.0.
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. [arXiv:1708.07747](https://arxiv.org/abs/1708.07747). MIT licence.

## Further reading

- Laurens van der Maaten and Geoffrey Hinton (2008), Visualizing data using t-SNE, *Journal of Machine Learning Research* 9, 2579-2605.
- Leland McInnes, John Healy and James Melville (2018), UMAP: Uniform manifold approximation and projection for dimension reduction, [arXiv:1802.03426](https://arxiv.org/abs/1802.03426).
- Martin Wattenberg, Fernanda Viégas and Ian Johnson (2016), [How to use t-SNE effectively](https://distill.pub/2016/misread-tsne/), *Distill*: interactive, and a model for this lesson's experiments.
- Dmitry Kobak and George Linderman (2021), Initialization is critical for preserving global data structure in both t-SNE and UMAP, *Nature Biotechnology* 39, 156-157.
- [Understanding UMAP](https://pair-code.github.io/understanding-umap/) by Andy Coenen and Adam Pearce, with 3D examples.

## Navigation

← Previous: [M09-03 Gaussian mixture models](../03-gaussian-mixture-models/) · ↑ [M09 Unsupervised Learning](../) · Next: [M09-05 Anomaly detection](../05-anomaly-detection/) →
