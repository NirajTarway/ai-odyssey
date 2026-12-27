# Naive Bayes

*M08 Supervised Learning · Part 3: Machine Learning · Lesson 5 of 10*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/05-naive-bayes/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/05-naive-bayes/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/05-naive-bayes/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/03-machine-learning/08-supervised/05-naive-bayes/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • turn a word into **evidence** with Bayes' theorem in odds form<br>• build a spam filter **from scratch** that matches scikit-learn<br>• explain why **smoothing** and **logarithms** are needed<br>• use **Gaussian** Naive Bayes for measurements<br>• recognise when the naive assumption hurts: double-counted evidence and overconfident probabilities<br>• **calibrate** a model whose probabilities you want to use |
| **Before you start** | [M01-10 Conditional probability and Bayes](../../../01-math/01-statistics/10-conditional-probability-bayes/), [M06-03 Bag of words](../../../02-data-science/06-feature-engineering/03-bag-of-words-tf-idf/), [M07-06 Classification metrics](../../07-ml-foundations/06-classification-metrics/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab |
| **Data** | [SMS Spam Collection](https://doi.org/10.24432/C5CC84) (5,574 messages; Almeida, Gómez Hidalgo and Yamakami, 2011) and the Palmer penguins. Without internet, simulated stand-ins, and the notebooks say so |

## The picture

![Three bar charts of word evidence. "Free prize! Call now to claim" totals +12.9 and is spam. "Are you free tonight? Call me" totals −3.9 and is ham. The first message with friendly words added totals −4.4 and passes as ham.](images/evidence-word-by-word.png)

*Each word votes for spam (red) or ham (blue), and the votes are added up. On the right, the spam message from the left with a few friendly words added: it now passes as ham.*

## Why it matters

Naive Bayes is Bayes' theorem used thousands of times at once. Training is just counting, so it takes milliseconds, works with thousands of features, and can explain every decision word by word. Many early email spam filters used it, and it's still a baseline worth beating for text. Its weaknesses teach something general, too: a model can make good **decisions** and still give bad **probabilities**.

## Intuition

You find an unread message. Most messages are fine, so you start out trusting it. Then you see *prize*: a word that's common in spam and unheard of among your friends, so your suspicion jumps. *Tonight* pulls you back a little. Naive Bayes does exactly this: it starts from how common spam is, and each word multiplies the odds by how much more common it is in spam than in ham.

It's called **naive** because it treats the words as unrelated clues. "Claim" and "prize" nearly always come together, but it counts them as two separate witnesses, although the second only repeats the first.

## Definition and formula

$$P(c \mid \text{features}) \;\propto\; P(c) \prod_{j} P(x_j \mid c)$$

| Symbol | Meaning |
|---|---|
| $P(c)$ | the **prior**: how common class $c$ is |
| $P(x_j \mid c)$ | how probable the value of feature $j$ is within class $c$ |
| $\prod$ | multiply over all features: the naive assumption |
| $\propto$ | proportional to: divide by the total over all classes to get probabilities |

For word counts, with smoothing: $P(w \mid c) = \dfrac{\text{count of } w \text{ in } c + \alpha}{\text{all words in } c + \alpha V}$, where $V$ is the number of different words. For measurements, $P(x_j \mid c)$ is the density of a normal distribution with the class's mean and standard deviation.

## Results from the lesson

| Topic | Finding |
|---|---|
| one word | "free" raises P(spam) from 0.126 to 0.741 |
| spam filter (test set) | catches 148 of 163 spam with 4 false alarms; logistic regression 144 and 3 |
| little training data | logistic regression is ahead at every size from 50 to 2,000 messages, against the common rule of thumb |
| smoothing | $\alpha$ from 0.1 to 1 works; with almost none, both kinds of mistake go up |
| penguins | Gaussian Naive Bayes 0.973 (CV); with the correlations included (QDA) 0.984 |
| double counting | 20 copies of one column cut the accuracy from 0.973 to 0.809 |
| overconfidence | among 930 messages called "certain ham", 5 were spam (fewer than 1 expected); calibration cuts the log loss from 0.090 to 0.060 |

![Two scatter plots of penguin bill length and depth with ellipses for three species. Naive Bayes draws upright ellipses and scores 0.934; QDA draws tilted ellipses that follow the points and scores 0.965.](images/naive-vs-correlated.png)

*The naive assumption, made visible: Gaussian Naive Bayes can only draw upright ellipses. The real clouds are tilted, because long bills are also deep bills.*

## The playground

| Section | What you do |
|---|---|
| The evidence meter | type a message and see each word's evidence |
| The whole vocabulary | hover over 923 words: how often in ham, how often in spam (works without a kernel) |
| The smoothing slider | slide $\alpha$ and watch the evidence shrink and the mistakes change (works without a kernel) |
| Bell surfaces in 3D | rotate three penguin species, with and without the naive assumption (works without a kernel) |
| **Learning message by message, live** | press ▶: the filter reads its messages one by one and gets tested on new ones |
| Quiz: evidence | seven questions |

## Exercises

1. The evidence of one word: "win" is 92 times as common in spam.
2. Score a message by hand, and match scikit-learn.
3. Two views of a word: multinomial against Bernoulli Naive Bayes.
4. Gaussian Naive Bayes from scratch, on the penguins.
5. How often is "certain" wrong? 19 misses where the model expected 0.21.
6. Challenge: catch 92% of the spam with under 0.5% false alarms, using Naive Bayes only.

## Choosing at a glance

| If... | Then |
|---|---|
| word counts, many features | `MultinomialNB`: a fast, explainable baseline |
| false alarms are very costly | also try `BernoulliNB` |
| measurements | `GaussianNB`; no scaling needed |
| strongly correlated features | drop near-copies, or use QDA or logistic regression |
| you need the probability, not just the class | `CalibratedClassifierCV` |
| data arrives in a stream | `partial_fit` |

<details>
<summary><b>Deep dive: Naive Bayes is a linear classifier</b></summary>

With two classes, the log-odds of multinomial Naive Bayes are

$$\log\frac{P(\text{spam} \mid x)}{P(\text{ham} \mid x)} = \underbrace{\log\frac{P(\text{spam})}{P(\text{ham})}}_{b_0} + \sum_w x_w \underbrace{\log\frac{P(w \mid \text{spam})}{P(w \mid \text{ham})}}_{b_w}$$

which has the same form as logistic regression: an intercept plus a weight per word. The two models search the same family of straight boundaries. They differ in how they pick the weights:

- Naive Bayes is **generative**: it models how each class produces messages, and reads off the weights by counting, one word at a time.
- Logistic regression is **discriminative**: it chooses all the weights together to make the *labels* as probable as possible, so correlated words share the credit instead of each claiming all of it.

Ng and Jordan (2001) showed that the generative model gets close to its own best with fewer examples, while the discriminative one has the lower error in the end if the naive assumption is false. Whether there is a range of sizes where Naive Bayes wins depends on the data; on these messages, against a regularised logistic regression, we found none.

Why does it classify so well although the assumption is false? Domingos and Pazzani (1997) showed that a classification is right whenever the *correct class gets the highest score*, however wrong the probabilities are. Double counting inflates the winner's lead, but usually doesn't change who wins.

</details>

## Summary

- Bayes' theorem in odds form: every clue multiplies the odds by how much more common it is in one class than in the other.
- The naive assumption (features are independent within each class) makes thousands of features manageable. Training is counting.
- Smoothing keeps unseen words from vetoing a class; logarithms keep the product from underflowing.
- Gaussian Naive Bayes fits one bell curve per feature and class, and needs no scaling.
- Repeated evidence is counted repeatedly: remove near-copies, and calibrate before you use the probabilities.

## Data and citation

- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: new collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259-262. [UCI](https://doi.org/10.24432/C5CC84), CC BY 4.0.
- Gorman, K. B., Williams, T. D., & Fraser, W. R. (2014). Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus *Pygoscelis*). *PLoS ONE*, 9(3), e90081. Data via [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/), CC0.

## Further reading

- Andrew Ng and Michael Jordan (2001), On discriminative vs. generative classifiers, *Advances in Neural Information Processing Systems* 14.
- Pedro Domingos and Michael Pazzani (1997), On the optimality of the simple Bayesian classifier under zero-one loss, *Machine Learning* 29, 103-130.
- scikit-learn, [Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html) and [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
- Gareth James, Daniela Witten, Trevor Hastie and Robert Tibshirani (2021), *[An Introduction to Statistical Learning](https://www.statlearning.com)*, 2nd ed., section 4.4 (free online).

## Navigation

← Previous: [M08-04 k-nearest neighbours](../04-k-nearest-neighbours/) · ↑ [M08 Supervised Learning](../) · Next: [M08-06 Support Vector Machines](../06-support-vector-machines/) →
