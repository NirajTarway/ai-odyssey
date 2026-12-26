# Anomaly Detection

*M09 Unsupervised Learning · Part 3: Machine Learning · Lesson 5 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/05-anomaly-detection/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/05-anomaly-detection/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/05-anomaly-detection/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/05-anomaly-detection/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • compare like with like: **contextual** anomalies and robust z-scores<br>• explain and use the **Isolation Forest**, the **Local Outlier Factor** and the **One-Class SVM**<br>• set the **contamination** with your capacity in mind<br>• judge a ranking by **precision at k** instead of the AUC<br>• make the most of a handful of confirmed cases |
| **Before you start** | [M04-05 outliers](../../../02-data-science/04-data-wrangling/05-detecting-handling-outliers/), [M07-06 classification metrics](../../07-ml-foundations/06-classification-metrics/), [M09-02 DBSCAN](../02-hierarchical-clustering-dbscan/) |
| **Time** | about 60 minutes for the lesson, 75 for the exercises |
| **Compute** | any computer, or Colab (each notebook runs in 1 to 3 minutes) |
| **Data** | taxi passengers in New York for 215 days ([Numenta Anomaly Benchmark](https://github.com/numenta/NAB)), and 207,831 card payments (66 MB). Without internet, simulated data replace them, and the notebooks say so |

## The picture

![Eight small charts of taxi passengers through a day, such as Thanksgiving, Christmas, New Year and a blizzard. In each, the red curve of the day departs clearly from the grey curve usual for that weekday.](images/strange-days-in-new-york.png)

*Eight strange days in New York's taxi traffic, each compared with an ordinary day of the same week. Nobody gave the detector a calendar of holidays.*

## Why it matters

Fraud, failing machines, intruders in a network, typing errors, sick patients among healthy ones: the most important rows in a table are often the rare ones. Usually nobody has labelled them, and the next one may look like nothing you've seen. So you learn what is normal, and ask about everything else.

## Intuition

**Isolation Forest.** Play "guess who" with random questions. "Is the amount above 312 euros?" "Is it before 5 a.m.?" An ordinary customer shares the answers with thousands of others, and you need many questions until only one person is left. The odd one is found after three.

**Local Outlier Factor.** A house 200 metres from its neighbours is normal in the countryside and strange in the middle of a city. LOF compares your distance to the neighbours with the distances that **they** are used to.

**One-Class SVM.** Pull a rubber band tightly around the normal cases. Whoever stands outside gets asked.

## Definitions

| Word | Meaning |
|---|---|
| **anomaly, outlier** | a case that doesn't fit what is normal in its context |
| **contextual anomaly** | an ordinary number at the wrong time or place: 5,000 taxi passengers at noon |
| **robust z-score** | (value − median) / (1.4826 · MAD), where the MAD is the median distance from the median |
| **contamination** | the share of cases you want reported; the algorithm doesn't find it out |
| **outlier / novelty detection** | search the data themselves / check new cases against a clean sample |
| **precision at k** | the share of real cases among the k strangest |

## Results from the lesson

Four detectors rank 70,000 new card payments, 125 of them fraudulent. They learned from 10,000 payments without labels.

| | ROC AUC | average precision | frauds in the first 100 checks |
|---|---|---|---|
| random checks | 0.50 | 0.00 | 0.2 |
| largest single z-score | 0.91 | 0.09 | 18 |
| Isolation Forest | 0.93 | 0.20 | 26 |
| Local Outlier Factor (50 neighbours) | 0.93 | **0.38** | **55** |
| One-Class SVM | 0.92 | 0.11 | 10 |

The AUC says "all the same". The team that checks the list sees a big difference.

| With a few confirmed frauds: logistic regression | 5 | 10 | 20 | 50 |
|---|---|---|---|---|
| average precision (mean of five samples) | 0.48 | 0.49 | 0.54 | **0.60** |

![Three scatter plots in rows and four detectors in columns. The area each detector considers normal is blue. In the ring, only the Mahalanobis distance calls the empty middle normal.](images/what-is-normal.png)

*What does each detector call normal (blue)? One cloud, two groups of different density, and a ring.*

![Curves of frauds found against payments checked. LOF rises fastest, the others lag behind, random checks stay near zero.](images/which-list-for-the-team.png)

*All four have an AUC above 0.9. But their first hundred reports are not equally useful.*

## The playground

| Section | What you do |
|---|---|
| Contamination in 3D | move the share of reports and see hits, misses and false alarms (works without a kernel) |
| Isolate the loner | cut by cut, until a point is alone (works without a kernel) |
| New York's strangest days | browse the top 20 and guess what happened (works without a kernel) |
| How many can you check? | from 10 to 2,000 checks: what does each detector deliver? (works without a kernel) |
| Detector lab | four worlds, four detectors, and a gang that fools LOF |
| Quiz | seven questions |

## Exercises

1. Outliers that hide themselves: mean and SD against median and MAD.
2. Judge a list: precision and recall at k.
3. Write the Local Outlier Factor.
4. The gang: how many neighbours does LOF need?
5. A detector that explains itself: New York's taxis.
6. Challenge: ten confirmed frauds.

## Choosing at a glance

```mermaid
flowchart TD
    A["looking for rare, strange cases"] --> B{"confirmed cases?"}
    B -- "a few dozen<br/>or more" --> C["classifier (M08-10),<br/>with a detector beside it"]
    B -- "none or a handful" --> D{"how many columns?"}
    D -- one --> E["robust z-score,<br/>compared with the same<br/>weekday, shop, machine ..."]
    D -- several --> F{"a clean sample<br/>of normal cases?"}
    F -- yes --> G["LOF with novelty=True<br/>or One-Class SVM"]
    F -- no --> H["Isolation Forest,<br/>or LOF with many neighbours"]
    E --> I["sort by the score,<br/>check from the top"]
    G --> I
    H --> I
    I --> J["write down the verdicts:<br/>they are your first labels"]
    J --> B
```

<details>
<summary><b>Deep dive: the formulas</b></summary>

**Isolation Forest.** Let $h(x)$ be the number of cuts until $x$ is alone, averaged over all trees. A random tree with $m$ rows (scikit-learn: 256) needs on average

$$c(m) = 2 H_{m-1} - \frac{2(m-1)}{m}, \qquad H_k = 1 + \tfrac{1}{2} + \dots + \tfrac{1}{k}$$

cuts. The score is

$$s(x) = 2^{-h(x) / c(m)}$$

It's close to 1 if $h$ is tiny, 0.5 if $h$ is average, and below 0.5 for points deep in the crowd. Trees stop after $\log_2 m$ levels, because only short paths matter. Small samples help: anomalies then stand out instead of forming groups of their own.

**Local Outlier Factor.** With $d_k(o)$, the distance of $o$ to its $k$-th neighbour, and $N(p)$, the $k$ neighbours of $p$:

$$\text{reach}(p, o) = \max(d_k(o), d(p, o)), \qquad \text{lrd}(p) = \Big( \tfrac{1}{k} \sum_{o \in N(p)} \text{reach}(p, o) \Big)^{-1}, \qquad \text{LOF}(p) = \frac{1}{k} \sum_{o \in N(p)} \frac{\text{lrd}(o)}{\text{lrd}(p)}$$

**Mahalanobis distance.** $d(x) = \sqrt{(x - \mu)^\top \Sigma^{-1} (x - \mu)}$. In scikit-learn, `EllipticEnvelope` estimates $\mu$ and $\Sigma$ from the most compact part of the data, so that outliers can't distort them.

**One-Class SVM.** In the kernel space, it separates the data from the origin with the largest margin. The parameter $\nu$ is an upper bound for the share of training points outside and a lower bound for the share of support vectors.

</details>

## Summary

- First ask: normal compared with what? A good comparison beats a clever algorithm.
- Isolation Forests count random cuts, LOF compares densities, the One-Class SVM draws a border.
- The detector gives a ranking. You decide where to cut it.
- Judge by precision at k. An AUC of 0.92 can hide a poor detector.
- Similar anomalies vouch for each other: clean the training sample, or use more neighbours.
- An anomaly is a question. A person has to answer it.

## Data and citation

- NYC taxi passengers: Numenta Anomaly Benchmark, [`nyc_taxi.csv`](https://github.com/numenta/NAB/tree/master/data), counted from the trip records of the New York City Taxi and Limousine Commission. MIT licence.
- Card payments: Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE CIDM 2015*. See [M08-10](../../08-supervised/10-handling-imbalanced-data/).

## Further reading

- Fei Tony Liu, Kai Ming Ting and Zhi-Hua Zhou (2008), Isolation forest, *ICDM 2008*, 413-422.
- Markus Breunig, Hans-Peter Kriegel, Raymond Ng and Jörg Sander (2000), LOF: identifying density-based local outliers, *SIGMOD 2000*, 93-104.
- Varun Chandola, Arindam Banerjee and Vipin Kumar (2009), Anomaly detection: a survey, *ACM Computing Surveys* 41(3).
- [PyOD](https://github.com/yzhao062/pyod): a Python library with dozens of further detectors.
- scikit-learn, [Novelty and outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html).

## Navigation

← Previous: [M09-04 PCA, t-SNE and UMAP](../04-pca-t-sne-umap/) · ↑ [M09 Unsupervised Learning](../) · Next: [M09-06 Association rules](../06-association-rules-market-basket/) →
