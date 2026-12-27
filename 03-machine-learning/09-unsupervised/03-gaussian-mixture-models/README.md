# Gaussian Mixture Models

*M09 Unsupervised Learning · Part 3: Machine Learning · Lesson 3 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/03-gaussian-mixture-models/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/03-gaussian-mixture-models/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/03-gaussian-mixture-models/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/03-gaussian-mixture-models/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • describe data as a sum of bell curves<br>• compute **soft memberships** with Bayes' theorem<br>• program the **EM algorithm**<br>• choose the shape of the clouds, and avoid bad starts<br>• choose the number of components with **BIC**, and know what it doesn't say<br>• use the density to find unusual cases, invent new ones and predict |
| **Before you start** | [M09-01 k-means](../01-k-means-clustering/), [M01-14 the normal distribution](../../../01-math/01-statistics/14-continuous-distributions/), [M01-10 Bayes' theorem](../../../01-math/01-statistics/10-conditional-probability-bayes/) |
| **Time** | about 60 minutes for the lesson, 75 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | 272 eruptions of the [Old Faithful](https://www.nps.gov/yell/planyourvisit/exploreoldfaithful.htm) geyser, and the [Palmer penguins](https://allisonhorst.github.io/palmerpenguins/). Without internet, simulated stand-ins, and the notebooks say so |

## The picture

![Four histograms of waiting times with two bell curves. The curves start at the wrong places and, after 1, 5 and 30 steps, each covers one of the two humps.](images/em-step-by-step.png)

*The EM algorithm on Old Faithful's waiting times: from a poor first guess, two bell curves find the two humps.*

## Why it matters

k-means puts everybody into exactly one group, even those who stand right between two. A Gaussian mixture says how sure it is. That's useful when a decision hangs on it: send the clear cases through, and let a person look at the doubtful ones. And because it describes the whole distribution, the same model can flag unusual cases and create new, realistic ones.

## Intuition

Old Faithful has two moods. After a short eruption, the next one comes in about 54 minutes; after a long one, in about 80. If you only write down the waiting times, you get one histogram with two humps. Nobody told you which mood each eruption had.

A mixture model works backwards: *which bell curves, added together, would produce this histogram?* It starts with a guess, asks for each eruption "which bell do you probably come from?", moves the bells accordingly, and repeats until nothing changes.

## Definitions

| Word | Meaning |
|---|---|
| **component** | one of the $K$ normal distributions in the sum |
| **weight** $\pi_j$ | the share of the data that comes from component $j$; all weights add up to 1 |
| **responsibility** | the probability that a point came from component $j$: its weighted height, divided by the sum of all weighted heights |
| **E step** | compute the responsibilities, with the bells fixed |
| **M step** | update weights, means and covariances, with the responsibilities fixed |
| **BIC** | $p \ln(n) - 2\ln(L)$: a fine for each of the $p$ learned numbers, minus the fit; lower is better |

| `covariance_type` | Shape of each component | Good for |
|---|---|---|
| `"spherical"` | a ball | many columns, very little data |
| `"diag"` | stretched along the axes | many columns |
| `"tied"` | one tilted ellipse, shared by all | groups of similar shape |
| `"full"` | its own tilted ellipse | few columns, enough rows |

## Results from the lesson

| Topic | Finding |
|---|---|
| waiting times | 36% short waits (mean 55 minutes), 64% long ones (80 minutes) |
| doubtful eruptions (less than 90% certain) | 13 from the wait alone, 1 from duration and wait together |
| one large and two small groups | agreement with the truth (ARI): k-means 0.08, mixture with the default start 0.26, best of 30 random starts **0.93** |
| three long stripes | 0.28, 0.01 and **1.00** |
| 342 penguins | ARI with the species **0.96** (k-means: 0.79) |
| a single skewed group | BIC asks for 5 bells: components aren't always groups |

![Six scatter plots. k-means cuts a large group and three long stripes in the wrong places. A mixture with the default start does too. The best of 30 random starts finds the true groups, each inside its own ellipse.](images/a-good-start-matters.png)

*A mixture can describe long and unequal groups, but EM has to start in a good place. The likelihood tells you which run was best.*

## The playground

| Section | What you do |
|---|---|
| The landscape of eruptions | turn the 3D density surface and change the number of hills (works without a kernel) |
| How sure are you? | move a wait along the axis and watch the two probabilities (works without a kernel) |
| EM, step by step | watch two badly placed ellipses find their groups (works without a kernel) |
| Four kinds of clouds | compare the covariance types for 1 to 6 components (works without a kernel) |
| Beat the algorithm | fit the mixture by hand with five sliders |
| **EM, live** | press ▶: guess the shares, fit the hills, and repeat |
| Quiz: soft clusters | seven questions |

## Exercises

1. Whose parcel is it? Bayes with two bells.
2. Count the parameters, and compute BIC yourself.
3. Write EM for any number of components.
4. One group or three? What skewed data does to BIC.
5. Who is doubtful? The penguins between the species.
6. Challenge: when will Old Faithful erupt again?

## Choosing at a glance

```mermaid
flowchart TD
    A["no labels, groups may overlap"] --> S{"are amounts or<br/>times very skewed?"}
    S -- yes --> L["take logarithms first"] --> C
    S -- no --> C{"many columns,<br/>few rows?"}
    C -- yes --> D["'diag' or 'tied',<br/>or reduce the columns (M09-04)"]
    C -- no --> F["'full'"]
    D --> B["fit K = 1, 2, 3, ...<br/>at least 10 starts each"]
    F --> B
    B --> M["lowest BIC;<br/>differences under 10 don't decide"]
    M --> Q{"do the components<br/>sit inside each other?"}
    Q -- yes --> N["one group of an odd shape:<br/>don't call them types"]
    Q -- no --> G["groups, with probabilities"]
```

<details>
<summary><b>Deep dive: why EM never makes things worse, and when it breaks</b></summary>

**Why not maximise directly?** The log-likelihood of a mixture is

$$\ln L = \sum_{i=1}^{n} \ln \sum_{j=1}^{K} \pi_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)$$

The sum **inside** the logarithm couples all parameters, so there's no formula for the maximum.

**The trick.** For any set of responsibilities $r_{ij}$ (each row adds up to 1), Jensen's inequality gives a lower bound:

$$\ln L \ \ge\ \sum_{i}\sum_{j} r_{ij} \ln \frac{\pi_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}{r_{ij}}$$

- The **E step** chooses the $r_{ij}$ that make the bound touch $\ln L$ at the current parameters. Those are exactly the responsibilities.
- The **M step** maximises the bound. That's easy, because the logarithm now stands next to a single normal distribution: the result is weighted averages.

The bound goes up and $\ln L$ lies above it, so $\ln L$ can't go down. The same idea, with a neural network in place of the bells, leads to variational autoencoders.

**k-means as a special case.** Give all components the same spherical variance $\sigma^2$ and let it shrink towards 0. The responsibilities become 0 or 1, and EM turns into k-means.

**When it breaks.** Put one component exactly on a single data point and let its variance go to 0. Its density there grows without limit, and so does the likelihood. The "best" mixture in this sense is useless. scikit-learn prevents it by adding `reg_covar` (0.000001) to each variance. With many duplicates or tiny groups, you may need more.

</details>

## Summary

- A Gaussian mixture is a weighted sum of normal distributions, with soft memberships from Bayes' theorem.
- EM alternates between memberships and parameters. Use at least 10 starts and keep the highest likelihood.
- Ellipses of any size and tilt make it more flexible than k-means; every bit of freedom costs parameters.
- BIC chooses the number of bells. Whether they are groups is for you to judge.
- The density is a bonus: unusual cases, new samples, predictions.

## Data and citation

- Old Faithful: 272 eruptions, published with [R](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/faithful.html) as `faithful` and with seaborn as `geyser`. See Azzalini, A., & Bowman, A. W. (1990), A look at some data on the Old Faithful geyser, *Applied Statistics* 39(3), 357-365.
- Horst, A. M., Hill, A. P., & Gorman, K. B. (2020). [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/). CC0.

## Further reading

- Arthur Dempster, Nan Laird and Donald Rubin (1977), Maximum likelihood from incomplete data via the EM algorithm, *Journal of the Royal Statistical Society, Series B* 39(1), 1-38.
- Gideon Schwarz (1978), Estimating the dimension of a model, *The Annals of Statistics* 6(2), 461-464: the origin of BIC.
- Chris Fraley and Adrian Raftery (2002), Model-based clustering, discriminant analysis, and density estimation, *Journal of the American Statistical Association* 97(458), 611-631.
- scikit-learn, [Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html).

## Navigation

← Previous: [M09-02 Hierarchical clustering and DBSCAN](../02-hierarchical-clustering-dbscan/) · ↑ [M09 Unsupervised Learning](../) · Next: [M09-04 PCA, t-SNE and UMAP](../04-pca-t-sne-umap/) →
