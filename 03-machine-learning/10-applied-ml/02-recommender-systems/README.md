# Recommender Systems

*M10 Applied ML & Ethics · Part 3: Machine Learning · Lesson 2 of 5*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/02-recommender-systems/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/02-recommender-systems/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/02-recommender-systems/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/10-applied-ml/02-recommender-systems/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • predict ratings with averages, **neighbours** and **matrix factorization**<br>• judge a list with **precision@k** and **recall@k**, and see why a good rating error isn't enough<br>• build a strong recommender in five lines (**EASE**)<br>• deal with new people and new items (**cold start**)<br>• recognise popularity bias and **feedback loops** |
| **Before you start** | [M02-08 SVD](../../../01-math/02-linear-algebra/08-svd-and-pca/), [M08-02 ridge regression](../../08-supervised/02-ridge-lasso-elastic-net/), [M09-06 association rules](../../09-unsupervised/06-association-rules-market-basket/) |
| **Time** | about 70 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab (each notebook runs in about 1 minute) |
| **Data** | [MovieLens](https://grouplens.org/datasets/movielens/) `ml-latest-small`: 100,836 ratings by 610 people. Without internet, simulated ratings replace them, and the notebooks say so |

## The picture

![Bar chart of precision at 10. The three models that predict stars reach 0.017 to 0.049. The most rated films reach 0.057. The two models trained on what people watch reach 0.077 and 0.086.](images/good-at-stars-bad-at-lists.png)

*The models that predict stars best make poor lists. Showing everyone the hits beats them; learning from what people watch beats the hits.*

## Why it matters

Films, music, news, jobs, products, people to follow: much of what we see online was picked by a recommender. It's one of the most used kinds of machine learning, and one of the easiest to judge with the wrong measure.

## Intuition

You ask a friend for a film. A friend who knows **films** says: "You liked *Alien*, so try another space horror." That's content-based filtering. A friend who knows **people** says: "Everybody I know who loves *Alien* also loves *Blade Runner*." That's collaborative filtering. The second friend doesn't need to know what the films are about, but is helpless with a film that nobody has seen yet.

## Definitions

| Word | Meaning |
|---|---|
| **rating matrix** | people × items; nearly all cells are empty |
| **content-based filtering** | suggests items that resemble what you liked, by their description |
| **collaborative filtering** | suggests what people with similar behaviour liked |
| **matrix factorization** | a few numbers for each person and each item; their dot product is the prediction |
| **explicit / implicit feedback** | stars and likes / views, clicks and purchases |
| **precision@k, recall@k** | share of the k suggestions that were hits / share of all favourites that were in the list |
| **cold start** | no data yet about a new person or item |
| **feedback loop** | the recommender learns from behaviour that it caused itself |

## Results from the lesson

Each person's last fifth of the ratings is the test.

| Method | Error in stars (RMSE) | Hits in ten suggestions (precision@10) |
|---|---|---|
| random | – | 0.004 |
| averages of person and film | 0.88 | 0.023 |
| neighbours | **0.86** | 0.017 |
| matrix factorization on stars | 0.88 | 0.049 |
| the most rated films, for everybody | – | 0.057 |
| SVD on seen / not seen | – | 0.077 |
| regression between films (EASE) | – | **0.086** |

The best predictor of stars makes the poorest lists of the serious methods. Showing everybody the hits is better than three clever models.

![Line chart of precision at 10 against the number of known films. The regression alone drops sharply when it knows only one film, and needs about twenty films to catch up with popularity. With a little popularity added, it stays at that level or above.](images/a-little-knowledge.png)

*Cold start: with one known film, the plain model is worse than with none. A little popularity repairs it.*

## The playground

| Section | What you do |
|---|---|
| A galaxy of films in 3D | fly through the hidden factors (works without a kernel) |
| Liked by the same people | pick a film, see its neighbours (works without a kernel) |
| How many patterns? | rebuild the table from 1 to 300 patterns (works without a kernel) |
| Hits or hidden gems? | trade accuracy for discovery (works without a kernel) |
| Your recommendations | rate films, get ten suggestions with reasons |
| **Learning tastes, live** | press ▶: people and films get their hidden numbers, rating by rating |
| Quiz | seven questions |

## Exercises

1. One enthusiastic vote: damped averages.
2. How good is a list? Precision and recall at k.
3. Films with the same audience: cosine similarity without a loop.
4. A new person walks in: update a model without training.
5. Not ten times the same: diversity.
6. Challenge: do the stars help after all?

## Choosing at a glance

```mermaid
flowchart TD
    A["what should this person see?"] --> B["baseline: most popular"]
    B --> C{"known behaviour<br/>of this person?"}
    C -- none --> D["popular items,<br/>ask for favourites"]
    C -- some --> E{"is the item new?"}
    E -- yes --> F["content: text, pictures,<br/>category"]
    E -- no --> G{"how many items?"}
    G -- "up to about 10,000" --> H["item-to-item:<br/>EASE, neighbours"]
    G -- more --> I["matrix factorization,<br/>two-tower networks"]
    D --> J["re-rank: variety, freshness,<br/>a few experiments"]
    F --> J
    H --> J
    I --> J
    J --> K["precision@k offline,<br/>then an A/B test"]
```

<details>
<summary><b>Deep dive: why EASE has a formula</b></summary>

Let $X$ be the people × items table of ones and zeros. We want weights $B$ so that $XB \approx X$, with a zero diagonal (an item may not predict itself):

$$\min_B \; \lVert X - XB \rVert^2 + \lambda \lVert B \rVert^2 \quad \text{with } B_{jj} = 0$$

Each column of $B$ is a separate ridge regression: predict item $j$ from all other items. With a Lagrange multiplier $\gamma_j$ for each condition $B_{jj} = 0$, setting the derivative to zero gives

$$B = P\,(X^\top X - \operatorname{diag}(\gamma)), \qquad P = (X^\top X + \lambda I)^{-1}$$

Since $P\,X^\top X = I - \lambda P$, this is $B = I - P \operatorname{diag}(\tilde\gamma)$ with $\tilde\gamma = \lambda + \gamma$. The condition $B_{jj} = 0$ forces $\tilde\gamma_j = 1 / P_{jj}$. So

$$B_{ij} = -\frac{P_{ij}}{P_{jj}} \;\; (i \neq j)$$

One matrix inverse solves thousands of regressions. The cost grows with the cube of the number of items, not with the number of people. That's why it's great for 10,000 items and hopeless for a million.

**Weights can be negative:** "saw this, so probably won't want that". Similarities between neighbours can't say this as clearly, since they look at pairs only, while a regression takes all other items into account.

</details>

## Summary

- Recommenders fill the empty cells of a people × items table.
- Collaborative filtering learns from behaviour, content-based filtering from descriptions.
- Measure lists, not stars. Compare with the most popular items.
- What people chose to watch says more than how many stars they gave. Both together are best.
- Damp when you know little. Leave room for variety and experiments.

## Data and citation

F. Maxwell Harper and Joseph A. Konstan (2015), The MovieLens Datasets: History and Context, *ACM Transactions on Interactive Intelligent Systems* 5(4), article 19. [doi:10.1145/2827872](https://doi.org/10.1145/2827872). The data set `ml-latest-small` (GroupLens, University of Minnesota) may be used for non-commercial purposes and redistributed under the same conditions; GroupLens doesn't endorse this course. The notebooks download an unchanged copy and compare its checksum.

## Further reading

- Yehuda Koren, Robert Bell and Chris Volinsky (2009), Matrix factorization techniques for recommender systems, *Computer* 42(8), 30-37.
- Harald Steck (2019), [Embarrassingly shallow autoencoders for sparse data](https://arxiv.org/abs/1905.03375).
- Maurizio Ferrari Dacrema, Paolo Cremonesi and Dietmar Jannach (2019), [Are we really making much progress?](https://arxiv.org/abs/1907.06902): well-tuned simple methods beat many neural ones.
- Google, [Recommendation systems course](https://developers.google.com/machine-learning/recommendation).

## Navigation

← Previous: [M10-01 Time series](../01-time-series-analysis-forecasting/) · ↑ [M10 Applied ML & Ethics](../) · Next: [M10-03 Model interpretability](../03-model-interpretability/) →
