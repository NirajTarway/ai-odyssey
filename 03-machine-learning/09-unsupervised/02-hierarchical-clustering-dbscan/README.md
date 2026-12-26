# Hierarchical Clustering and DBSCAN

*M09 Unsupervised Learning · Part 3: Machine Learning · Lesson 2 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/02-hierarchical-clustering-dbscan/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • build a tree of clusters and read a **dendrogram**<br>• choose a **linkage**: single, complete, average or Ward<br>• explain **DBSCAN**: core points, border points, noise<br>• choose `eps` and `min_samples`<br>• cluster places on the globe with correct distances<br>• use **HDBSCAN** for groups of different density |
| **Before you start** | [M09-01 k-means](../01-k-means-clustering/) |
| **Time** | about 60 minutes for the lesson, 75 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [earthquakes of magnitude 6 or more](https://earthquake.usgs.gov/earthquakes/search/), 2000 to 2024 (3,729; US Geological Survey), and the [Palmer penguins](https://allisonhorst.github.io/palmerpenguins/). Without internet, simulated stand-ins, and the notebooks say so |

## The picture

![Two half-moons of points with faint circles around the core points. A few hollow border points sit at the edges, and black crosses mark noise.](images/core-border-noise.png)

*DBSCAN on two half-moons. Core points (filled) have a crowd around them, border points (hollow) stand at its edge, crosses are noise.*

## Why it matters

k-means asks "how many groups?" before you've seen any, and it only thinks in round groups. Real groups form family trees (species, genera, families), or follow rivers, roads and coastlines. Real data also contain loners that belong nowhere. The two methods of this lesson deal with that.

## Intuition

**Hierarchical clustering** works like a family tree drawn backwards. The two most similar people are joined first, then the next two, or a person and a pair, until everyone is in one family. Afterwards you decide how close relatives must be to count as one family.

**DBSCAN** works like a rumour. Someone in a crowd tells everyone within earshot. Those who stand in a crowd themselves pass it on. The rumour follows the crowd around any corner, and stops at empty space. Those who never hear anything are noise.

## Definitions

| Linkage | Distance between two groups | Finds |
|---|---|---|
| **single** | closest pair | chains, also through stray points |
| **complete** | farthest pair | compact groups |
| **average** | mean over all pairs | in between |
| **Ward** | the rise of the inertia if they merge | round groups of similar size |

| DBSCAN word | Meaning |
|---|---|
| `eps` | the radius of the neighbourhood |
| `min_samples` | how many points make a crowd (the point itself counts) |
| **core point** | at least `min_samples` points within `eps` |
| **border point** | not core, but within `eps` of a core point |
| **noise** | neither; label −1 |

## Results from the lesson

| Topic | Finding |
|---|---|
| two half-moons | single linkage and DBSCAN separate them perfectly; complete, average and Ward linkage don't (ARI 0.24 to 0.33) |
| 342 penguins, three clusters | Ward's tree agrees with the species at ARI 0.92 (k-means: 0.79); single linkage makes a "cluster" of one bird |
| earthquakes, 250 km, 10 per neighbourhood | 27 zones along the plate boundaries, 17% noise |
| the same with 400 km | the western Pacific from Alaska to New Zealand becomes one zone |
| groups of different density | no single `eps` works; HDBSCAN finds all three |

![Left: the distance to the 10th nearest earthquake, sorted, with a bend near 250 km. Right: a world map of 3,729 strong earthquakes; coloured bands follow the edges of the Pacific, Indonesia and South America, scattered grey points are noise.](images/cracks-in-the-earth.png)

*DBSCAN knows nothing about plate tectonics. It only follows crowds of earthquakes, and draws the borders of the plates.*

## The playground

| Section | What you do |
|---|---|
| Cut the tree | move the cut through a dendrogram and see the groups change (works without a kernel) |
| The rumour spreads | watch DBSCAN grow a cluster from a single point (works without a kernel) |
| Turn the globe | group 3,729 earthquakes and rotate the Earth (works without a kernel) |
| Too small, too large | change `eps` on three shapes at once (works without a kernel) |
| The arena | let five methods compete on five data sets |
| Quiz: trees and crowds | seven questions |

## Exercises

1. Three distances between two groups.
2. Core, border or noise? Ten shops along a street.
3. Write DBSCAN.
4. Let the tree suggest a cut.
5. Distances on the globe, and what goes wrong with plain degrees.
6. Challenge: five groups and some dust.

## Choosing at a glance

```mermaid
flowchart TD
    A["no labels, looking for groups"] --> B{"what is a group?"}
    B -- "a centre with followers" --> K["k-means<br/>(M09-01)"]
    B -- "overlapping clouds" --> G["Gaussian mixture<br/>(M09-03)"]
    B -- "groups inside groups" --> H["hierarchical, Ward<br/>up to about 10,000 rows"]
    B -- "a crowd of any shape, plus loners" --> D{"same density<br/>everywhere?"}
    D -- "yes, and distances have a meaning" --> E["DBSCAN"]
    D -- "no, or unknown" --> F["HDBSCAN"]
```

<details>
<summary><b>Deep dive: how HDBSCAN gets rid of eps</b></summary>

1. **Core distance.** For each point, take the distance to its `min_samples`-th neighbour. It's small in crowds and large for loners.
2. **Mutual reachability.** Between two points $a$ and $b$, use
$$d(a, b) = \max\big(\text{core}(a),\ \text{core}(b),\ \lVert a - b \rVert\big)$$
   This pushes loners away from everything and leaves crowds as they are.
3. **A tree.** Run single linkage on these distances. Cutting this tree at height $h$ gives (almost) the DBSCAN clusters for `eps` = $h$, so the tree contains the results for **all** values of `eps`.
4. **Pick the survivors.** Go down the tree. Whenever a group splits into two parts of at least `min_cluster_size`, that's a real split; smaller parts are just points falling off. Keep the clusters that persist over the longest range of densities.

So the two methods of this lesson meet: HDBSCAN is single linkage, made robust against stray points by DBSCAN's idea of density.

</details>

## Summary

- Hierarchical clustering merges the closest groups step by step. One dendrogram holds the answers for every number of clusters.
- The linkage decides which shapes you find. Ward for compact groups, single for clean chains.
- DBSCAN needs no number of clusters, finds any shape and marks noise. `eps` is its critical setting.
- HDBSCAN handles different densities, and is a good default for exploring.
- For places on Earth, use points in space or the haversine distance, never plain degrees.

## Data and citation

- U.S. Geological Survey, [ANSS Comprehensive Earthquake Catalog](https://earthquake.usgs.gov/earthquakes/search/). Public domain.
- Horst, A. M., Hill, A. P., & Gorman, K. B. (2020). [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/). CC0.

## Further reading

- Joe Ward (1963), Hierarchical grouping to optimize an objective function, *Journal of the American Statistical Association* 58, 236-244.
- Martin Ester, Hans-Peter Kriegel, Jörg Sander and Xiaowei Xu (1996), A density-based algorithm for discovering clusters in large spatial databases with noise, *Proceedings of KDD-96*, 226-231.
- Ricardo Campello, Davoud Moulavi and Jörg Sander (2013), Density-based clustering based on hierarchical density estimates, *PAKDD 2013*, 160-172.
- [How HDBSCAN works](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html): the deep dive with pictures.
- scikit-learn, [Comparing different clustering algorithms on toy datasets](https://scikit-learn.org/stable/auto_examples/cluster/plot_cluster_comparison.html).

## Navigation

← Previous: [M09-01 k-means clustering](../01-k-means-clustering/) · ↑ [M09 Unsupervised Learning](../) · Next: [M09-03 Gaussian mixture models](../03-gaussian-mixture-models/) →
