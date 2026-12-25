# Probability basics: sample spaces, rules and counting

*M01 Statistics & Probability · Part 1: Math · Lesson 9 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/09-probability-basics-sets-counting/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/09-probability-basics-sets-counting/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/09-probability-basics-sets-counting/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/09-probability-basics-sets-counting/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read a probability as a long-run frequency, and watch it settle in a simulation<br>• list a sample space and compute an event's probability by counting outcomes<br>• combine events with "and", "or" and "not", and use the complement and addition rules<br>• count arrangements with permutations and combinations, without listing them<br>• check any probability answer with a quick simulation |
| **Before you start** | [Lesson 1: Types of data](../01-types-of-data/) and basic Python (lists, loops). The earlier lessons help but aren't required |
| **Time** | about 105 minutes (lesson 45, playground 25, exercises 35) |
| **Compute** | any laptop or free Google Colab, no GPU. The Titanic data downloads in a second, and the Powerball draws come from New York State's open-data portal; both have offline fallbacks |

## The picture

![Curve of the probability that at least two people share a birthday, by group size. It crosses 50% at 23 people and is close to 100% at 60.](images/birthday-problem.png)

*How many people do you need for a better-than-even chance of a shared birthday? Only 23.*

## Why it matters

The first eight lessons **described** data we already had. From here on, we reason about what we **haven't** seen yet: the next customer, the next measurement, the next prediction. The language for that is probability.

- **Everyday decisions:** "a 30% chance of rain", "a 1 in 13,983,816 chance of winning the lottery", "a 5% false-alarm rate". You need to know what these numbers mean, and how they combine.
- **Intuition fails, in predictable ways:** in a group of just 23 people, two probably share a birthday. Gamblers in the 1600s lost money because one bet with a 0.518 chance of winning "felt" the same as another with 0.491.
- **Machine learning:** a classifier's output is a probability; data is split into training and test sets at random; a model is evaluated by how often it's right. All of it rests on the rules in this lesson.

## Intuition

**A probability is a long-run share.** Roll a die once and anything can happen. Roll it 10,000 times and the share of sixes settles near 1/6. Probability is the number it settles on.

**When all outcomes are equally likely, a probability is a count:**

```
                     number of outcomes in the event
   P(event)  =  ----------------------------------------
                 number of outcomes in the sample space

   two dice: 36 equally likely outcomes        "sum is 7": 6 of them
       1  2  3  4  5  6                         -> P = 6/36 = 1/6
   1   .  .  .  .  .  7
   2   .  .  .  .  7  .
   3   .  .  .  7  .  .
   ...
```

So most of the work is **counting**, and when counting gets hard, **simulation** gives an answer you can check.

## Definitions

| Term | Definition |
|---|---|
| **experiment** | anything with an uncertain outcome: a coin flip, a roll of two dice, a passenger picked at random |
| **sample space** (S) | the set of all possible outcomes: 36 for two dice, 891 passengers for the Titanic |
| **event** | a set of outcomes, such as "the sum is 7" or "the passenger survived" |
| **A and B** (A ∩ B) | both happen: the **intersection** of the two sets |
| **A or B** (A ∪ B) | at least one happens: the **union** |
| **not A** (Aᶜ) | A doesn't happen: the **complement** |
| **mutually exclusive** | A and B can't both happen: A ∩ B is empty |
| **independent** | knowing that one happened doesn't change the chance of the other (dice rolls, coin flips) |
| **permutation** | an **ordered** selection: perm(n, k) = n! / (n − k)! |
| **combination** | an **unordered** selection: comb(n, k) = n! / (k! (n − k)!) |

### The rules

| Rule | Formula | Example from the lesson |
|---|---|---|
| range | 0 ≤ P(A) ≤ 1, and P(S) = 1 | every probability is a share of the sample space |
| complement | P(not A) = 1 − P(A) | P(at least one six in 4 rolls) = 1 − (5/6)⁴ = 0.518 |
| addition | P(A or B) = P(A) + P(B) − P(A and B) | Titanic: P(female or first class) = 0.4893; forgetting the overlap gives 0.5948 and counts 94 women twice |
| multiplication (independent events only) | P(A and B) = P(A) × P(B) | P(two sixes) = 1/6 × 1/6 = 1/36 |
| "at least once" | 1 − (1 − p)ⁿ | a double six in 24 rolls: 1 − (35/36)²⁴ = 0.491 |

### Which counting formula?

| | Order matters | Order doesn't matter |
|---|---|---|
| **Repeats allowed** | nᵏ (PINs: 10⁴ = 10,000) | (rarely needed here) |
| **No repeats** | perm(n, k) (gold, silver, bronze from 8: 336) | comb(n, k) (a 6-from-49 lottery: 13,983,816) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| de Méré's bets: a six in 4 rolls, a double six in 24 rolls | 0.5177 and 0.4914: the first wins more often than it loses, the second doesn't |
| a flush in a 5-card poker hand | 5,148 / 2,598,960 = 0.00198 |
| two people sharing a birthday in a group of 23 | 0.507 (253 pairs that could match) |
| simulation error with 100 vs 100,000 repetitions | about 0.03 vs 0.001: 100 times the work buys 10 times the accuracy |

<details>
<summary><strong>Optional deep dive: the axioms, inclusion-exclusion and simulation error</strong></summary>

### Kolmogorov's axioms

All of probability follows from three rules, set out by Andrey Kolmogorov in 1933: probabilities are never negative, the whole sample space has probability 1, and for mutually exclusive events probabilities add. The complement and addition rules are consequences: for example, A and not A are mutually exclusive and together make up S, so P(A) + P(not A) = 1.

### Inclusion-exclusion for three events

The addition rule extends to more events by alternately adding and subtracting overlaps:

P(A ∪ B ∪ C) = P(A) + P(B) + P(C) − P(A ∩ B) − P(A ∩ C) − P(B ∩ C) + P(A ∩ B ∩ C)

The triple overlap is subtracted three times by the pairwise terms, so it has to be added back once.

### Why simulation error shrinks like 1 / √N

A simulated probability is the share of N independent repetitions in which the event happened. Its typical error is √(p(1 − p) / N): to make it 10 times smaller you need 100 times more repetitions. You'll see where this formula comes from in [Lesson 16 (law of large numbers and the central limit theorem)](../16-lln-and-clt/).

### Counting with the "stars and bars" trick

The one empty cell in the counting table, unordered selections **with** repeats (like choosing 3 scoops from 5 ice-cream flavours, where two scoops of one flavour are allowed), is counted by comb(n + k − 1, k): 35 for the ice cream.

</details>

## Summary

- **A probability is a long-run share**, a number from 0 to 1. Simulations show it settling as the repetitions grow.
- **With equally likely outcomes, probability = favourable outcomes / all outcomes.** List the sample space with `itertools.product` when it's small.
- **Events are sets.** "And" is the intersection, "or" the union, "not" the complement. Draw a Venn diagram when in doubt.
- **Complement rule:** for "at least one", compute 1 − P(none). **Addition rule:** subtract the overlap, or you count it twice.
- **Multiply probabilities only for independent events.** On the Titanic, P(survived and female) is almost double P(survived) × P(female).
- **Count instead of listing:** nᵏ, perm(n, k) and comb(n, k) (`math.perm`, `math.comb`).
- **Check every answer with a simulation.** 100 times more repetitions make it 10 times more accurate.

## Further reading

- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press. Chapter 1 covers this lesson; the book and Harvard's Stat 110 lectures are free online at [stat110.net](https://stat110.net).
- [Seeing Theory](https://seeing-theory.brown.edu/basic-probability/), Brown University. Visual, interactive introduction to the same ideas.
- P. Diaconis and F. Mosteller (1989), "Methods for Studying Coincidences", *Journal of the American Statistical Association* 84(408): 853–861. Birthday problems and why coincidences are so common.
- New York State, [Lottery Powerball Winning Numbers: Beginning 2010](https://data.ny.gov/Government-Finance/Lottery-Powerball-Winning-Numbers-Beginning-2010/d6yy-54nr). The data for the challenge.

## Navigation

← Previous: [M01-08 Correlation vs causation](../08-correlation-vs-causation/) · Next: [M01-10 Conditional probability and Bayes](../10-conditional-probability-bayes/) →
