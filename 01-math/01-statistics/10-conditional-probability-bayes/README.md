# Conditional probability, the law of total probability and Bayes' theorem

*M01 Statistics & Probability · Part 1: Math · Lesson 10 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/10-conditional-probability-bayes/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/10-conditional-probability-bayes/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/10-conditional-probability-bayes/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/10-conditional-probability-bayes/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • compute conditional probabilities, by counting inside the condition or filtering a table<br>• tell P(A \| B) from P(B \| A), and spot the prosecutor's and base-rate fallacies<br>• check two events for independence<br>• split a probability into cases with the law of total probability (tree diagrams)<br>• apply Bayes' theorem with natural frequencies, to medical tests and to a spam filter |
| **Before you start** | [Lesson 9: Probability basics](../09-probability-basics-sets-counting/) |
| **Time** | about 120 minutes (lesson 50, playground 30, exercises 40) |
| **Compute** | any laptop or free Google Colab, no GPU. The Titanic and SMS spam data download in a second, each with an offline fallback |

## The picture

![Grid of 10,000 people for a disease that 1% have. 90 sick people test positive, in red, next to 891 healthy people who also test positive, in blue.](images/positive-test.png)

*You test positive for a rare disease. Of the 981 people with a positive test, only the 90 in red are ill: 9.2%.*

## Why it matters

Almost every useful probability is a conditional one: the chance of rain **given** today's weather map, of default **given** a credit history, of spam **given** the words in a message. And the most common mistake with them is turning them around.

- **Medicine:** with a disease that 1% of people have, a test that catches 90% of cases and gives 9% false alarms is right only **9.2%** of the time when it's positive. Studies found that most doctors guess 70-90%.
- **Law:** "a 1 in 1,000 chance of this evidence if the suspect is innocent" is not "a 1 in 1,000 chance that the suspect is innocent". Confusing the two has convicted innocent people.
- **Machine learning:** naive Bayes classifiers apply Bayes' theorem directly, and **precision** is a posterior probability: a classifier for a rare class can have excellent recall and still produce mostly false alarms.

## Intuition

**"Given B" shrinks the world to the B cases, and we count again inside it.** Two dice add up to 8 with probability 5/36; once you know the first die is a 6, only 6 outcomes remain and one of them adds up to 8: 1/6.

**Bayes with natural frequencies:** imagine 10,000 people taking the medical test.

```
                       10,000 people
                  /                     \
          100 sick                       9,900 healthy
        /         \                     /             \
   90 positive   10 negative      891 positive     9,009 negative

   positive tests: 90 + 891 = 981, of which 90 are sick  ->  P(sick | positive) = 90 / 981 = 9.2%
```

A small share of a **huge** group (the false alarms) outnumbers a large share of a **small** group (the true positives). That's the base rate at work.

## Definitions

| Term | Definition |
|---|---|
| **conditional probability** | P(A \| B) = P(A and B) / P(B): the share of the B cases in which A also happens |
| **multiplication rule** | P(A and B) = P(B) × P(A \| B), for any two events |
| **independent events** | P(A \| B) = P(A): knowing B doesn't change the chance of A. Only then P(A and B) = P(A) × P(B) |
| **law of total probability** | P(A) = Σ P(Bᵢ) P(A \| Bᵢ) over cases Bᵢ that don't overlap and cover everything: a weighted average |
| **Bayes' theorem** | P(A \| B) = P(B \| A) P(A) / P(B) |
| **prior / likelihood / posterior** | P(A) before the evidence / P(B \| A), how well A explains the evidence / P(A \| B) after it |
| **sensitivity** (recall) | P(positive \| condition): the share of real cases the test catches |
| **specificity** | P(negative \| no condition); 1 − specificity is the **false-positive rate** |
| **positive predictive value** (precision) | P(condition \| positive): what a positive result actually means |
| **base-rate fallacy** | judging by the test's accuracy and ignoring how rare the condition is |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| Titanic: P(survived \| first class) vs P(first class \| survived) | 0.630 vs 0.398 |
| Titanic: P(survived \| female, first class) vs P(survived \| male, third class) | 0.968 vs 0.135 |
| medical test (1% prevalence, 90% sensitivity, 91% specificity): P(sick \| positive) | 0.092; after a second positive test 0.503, after a third 0.910 |
| the same test where 30% are sick | 0.811 |
| Monty Hall: stay vs switch | 1/3 vs 2/3 |
| real text messages: P(free \| spam) vs P(spam \| free) | 0.228 vs 0.742 |
| naive Bayes spam filter on unseen messages (challenge) | 98.7% accuracy, precision 0.99, recall 0.91; precision would fall to 0.87 if only 1% of messages were spam |

<details>
<summary><strong>Optional deep dive: odds, likelihood ratios and why naive Bayes works</strong></summary>

### Bayes' theorem in odds form

Write beliefs as **odds**, P(A) / P(not A). Then Bayes' theorem becomes a single multiplication:

posterior odds = prior odds × **likelihood ratio**, where the likelihood ratio is P(evidence | A) / P(evidence | not A).

For the medical test the likelihood ratio of a positive result is 0.90 / 0.09 = 10. Prior odds of 1 : 99 become 10 : 99 (a probability of 9.2%), then 100 : 99 after a second positive test (50.3%), then 1,000 : 99 (91%). Independent pieces of evidence simply multiply their likelihood ratios, and taking logarithms turns the products into sums: that's the "log-odds" score of the naive Bayes filter in the challenge.

### Why "naive" Bayes works even though words aren't independent

Naive Bayes multiplies P(word | spam) for all words as if they were independent given the label. They aren't ("cash" and "prize" go together), so its probabilities are usually too extreme (very close to 0 or 1). But a classifier only needs the **ranking** to be right: which side of the threshold a message lands on. That often survives the naive assumption, which is why naive Bayes remains a strong, fast baseline for text.

### Bayes with continuous evidence

The same theorem works when the evidence is a measurement instead of a yes/no result: the likelihood becomes a probability **density** (Lesson 14). Bayesian statistics ([Lesson 29](../29-intro-bayesian-inference/)) applies it to whole distributions of unknown parameters: prior distribution × likelihood → posterior distribution.

</details>

## Summary

- **P(A | B) = P(A and B) / P(B):** keep only the B cases, then count.
- **P(A | B) ≠ P(B | A).** Ask which group is the denominator.
- **Independence means P(A | B) = P(A).** Check it; don't assume it.
- **Law of total probability:** an overall rate is a weighted average of the rates in each case. In a tree, multiply along the paths and add the ends.
- **Bayes' theorem:** posterior ∝ likelihood × prior. Use **natural frequencies** (imagine 10,000 people) to get it right.
- **Base rates matter:** for rare conditions, false alarms dominate. Precision in ML is the same calculation.

## Further reading

- G. Gigerenzer (2002), *Reckoning with Risk: Learning to Live with Uncertainty* (US title: *Calculated Risks*), Penguin. Natural frequencies, and how doctors and courts misread probabilities.
- A. Tversky and D. Kahneman (1982), "Evidential impact of base rates", in *Judgment under Uncertainty: Heuristics and Biases*, Cambridge University Press. The taxi problem.
- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press, chapter 2. Free online at [stat110.net](https://stat110.net).
- T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami (2011), "Contributions to the Study of SMS Spam Filtering: New Collection and Results", *DocEng 2011*. The [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) used in the lesson.
- P. Graham (2002), [*A Plan for Spam*](https://paulgraham.com/spam.html). The essay that popularised Bayesian spam filters.

## Navigation

← Previous: [M01-09 Probability basics](../09-probability-basics-sets-counting/) · Next: [M01-11 Random variables, expectation and variance](../11-random-variables-expectation-variance/) →
