# Association Rules and Market-Basket Analysis

*M09 Unsupervised Learning · Part 3: Machine Learning · Lesson 6 of 6*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/06-association-rules-market-basket/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/06-association-rules-market-basket/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/06-association-rules-market-basket/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/09-unsupervised/06-association-rules-market-basket/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • compute **support**, **confidence** and **lift**, and spot rules that only sound good<br>• explain and write the **Apriori** algorithm<br>• find rules with `mlxtend` and draw them as a network<br>• test rules against a **shuffled shop** and against later data<br>• turn rules into recommendations and measure them |
| **Before you start** | [M01-10 conditional probability](../../../01-math/01-statistics/10-conditional-probability-bayes/), [M09-04](../04-pca-t-sne-umap/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab (each notebook runs in about a minute) |
| **Data** | 19,773 baskets of a British online gift shop, 2010 to 2011 ([UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), 45 MB). Without internet, simulated baskets replace them, and the notebooks say so |

## The picture

![Histogram of the lift for all pairs of products. In the shuffled shop, the values gather around 3.3, not 1. In the real shop they spread more widely, with a long tail to the right.](images/chance-has-a-lift-of-three.png)

*"A lift above 1 means a connection"? In this shop, a few giant baskets give a typical lift of 3.3 to products that have nothing to do with each other.*

## Why it matters

"Customers who bought this also bought..." is one of the oldest and most useful ideas in data science. It needs no labels and no model, only counting. The same method finds drugs that are prescribed together, web pages that are visited together, and error messages that arrive in pairs. But with thousands of products there are millions of pairs, and many of them look good by accident.

## Intuition

Three friends report on the same supermarket:

- **Support** counts: "4 of 10 customers had bread **and** butter."
- **Confidence** follows one group: "Of those with jam, all took butter."
- **Lift** compares: "That's twice as often as everybody else."

And a fourth, more sceptical friend mixes up all the baskets and asks: "Would you have found this here, too?"

## Definitions

For a rule "if A, then B":

| Word | Meaning | Formula |
|---|---|---|
| **support** | share of all baskets with A and B | $P(A \cap B)$ |
| **confidence** | share of the baskets with A that also contain B | $P(B \mid A)$ |
| **lift** | how many times as often as usual | $P(B \mid A) / P(B)$ |
| **frequent set** | a set of products whose support reaches the minimum you chose | |
| **Apriori** | an algorithm that counts a set only if all its parts are frequent | |

## Results from the lesson

| | |
|---|---|
| possible triples of the 302 products that are in at least 2% of the baskets | 4,545,100 |
| triples that Apriori has to count | **67** |
| pairs in at least 2% of the baskets: real shop / shuffled shop | 90 / **0** |
| typical lift of two products: real shop / shuffled shop | 2.7 / **3.3** |
| average confidence of the best rules: until August / from September | 56% / **53%** |
| five suggestions contain the hidden product: best-sellers / rules | 3% / **22%** |

![Histogram of the lift for all pairs of products. In the shuffled shop, the values gather around 3.3. In the real shop they spread more widely, with a long tail to the right.](images/chance-has-a-lift-of-three.png)

*"A lift above 1 means a connection"? In this shop, a few giant baskets give a typical lift of 3.3 to products that have nothing to do with each other.*

![Network of products. Bags form one large island; teacups, alarm clocks, cake cases and others form small ones.](images/islands-of-products.png)

*Rules with a confidence of at least 40%. Nobody told the algorithm which products belong to the same series.*

## The playground

| Section | What you do |
|---|---|
| Climb the Apriori ladder | move the minimum support and see which of 31 sets need no counting (works without a kernel) |
| A cloud of rules in 3D | turn support, confidence and lift, and read each rule (works without a kernel) |
| The giants in the shop | leave out huge baskets and watch the lift of pure chance (works without a kernel) |
| Rule network | draw your own map with three limits |
| Fill a basket | pick products and get suggestions |
| Quiz | seven questions |

## Exercises

1. Three numbers for a rule.
2. The coffee trap: a confidence of 75% that means nothing.
3. The heart of Apriori: join and prune.
4. Partners for the cake stand, in the real shop.
5. How high is a lift by chance?
6. Challenge: five suggestions.

## From baskets to a decision

```mermaid
flowchart TD
    A["baskets"] --> B["clean: no cancellations,<br/>postage or fees"]
    B --> C["choose a minimum support:<br/>start high, go down slowly"]
    C --> D["frequent sets<br/>(Apriori, FP-growth)"]
    D --> E["rules with enough confidence"]
    E --> F{"lift clearly above<br/>a shuffled shop?"}
    F -- no --> X["chance: drop it"]
    F -- yes --> G{"still true in<br/>later baskets?"}
    G -- no --> Y["expired: drop it"]
    G -- yes --> H{"what for?"}
    H -- "suggest products" --> I["use the confidence,<br/>measure the hit rate"]
    H -- "change prices<br/>or shelves" --> J["run an experiment first"]
```

<details>
<summary><b>Deep dive: why big baskets raise the lift</b></summary>

Suppose A and B are independent **within** each kind of basket. A share $w$ of the baskets are giants, in which each product turns up with probability $g$. In the others, the probability is $s$. Then

$$P(A) = P(B) = w g + (1 - w) s, \qquad P(A \cap B) = w g^2 + (1 - w) s^2$$

$$\text{lift} = \frac{w g^2 + (1 - w) s^2}{(w g + (1 - w) s)^2} = 1 + \frac{w (1 - w)(g - s)^2}{(w g + (1 - w) s)^2}$$

The second term is never negative. It's zero only if there is just one kind of basket, or if both kinds take products equally often. With 5% giants, $g = 0.8$ and $s = 0.05$, the lift is 4.5 (exercise 5).

This is a relative of Simpson's paradox: two things that are unrelated in every group look related in the mixture. A shuffled shop keeps the size of each basket, so it contains this effect and nothing else. The idea is known as **swap randomization** (Gionis and others, 2007).

**Other measures.** *Leverage* is $P(A \cap B) - P(A) P(B)$: the difference instead of the ratio, which favours common products. *Conviction* is $(1 - P(B)) / (1 - \text{confidence})$. Neither solves the problem of mixed baskets.

</details>

## Summary

- Support says how common, confidence how reliable, lift how surprising.
- A confidence without the usual share next to it is worthless.
- Apriori: a set can't be more frequent than its parts.
- Big baskets inflate the lift. Shuffle the shop to see what chance alone does.
- Rules make a simple, good recommender. They don't prove a cause.

## Data and citation

- Chen, D. (2015). [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail). UCI Machine Learning Repository. CC BY 4.0. Cancellations, postage, fees and entries without a price are left out, and product names are unified.
- Chen, D., Sain, S. L., & Guo, K. (2012). Data mining for the online retail industry: a case study of RFM model-based customer segmentation using data mining. *Journal of Database Marketing & Customer Strategy Management*, 19, 197-208.

## Further reading

- Rakesh Agrawal and Ramakrishnan Srikant (1994), Fast algorithms for mining association rules, *VLDB 1994*, 487-499.
- Jiawei Han, Jian Pei and Yiwen Yin (2000), Mining frequent patterns without candidate generation, *SIGMOD 2000*, 1-12.
- Aristides Gionis, Heikki Mannila, Taneli Mielikäinen and Panayiotis Tsaparas (2007), Assessing data mining results via swap randomization, *ACM Transactions on Knowledge Discovery from Data* 1(3).
- Daniel Power (2002), [What is the "true story" about data mining, beer and diapers?](http://www.dssresources.com/newsletters/66.php)
- [mlxtend user guide](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/).

## Navigation

← Previous: [M09-05 Anomaly detection](../05-anomaly-detection/) · ↑ [M09 Unsupervised Learning](../) · Next: [M10 Applied ML & Ethics](../../10-applied-ml/) →
