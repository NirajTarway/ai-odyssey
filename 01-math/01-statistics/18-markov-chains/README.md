# Markov chains

*M01 Statistics & Probability · Part 1: Math · Lesson 18 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/18-markov-chains/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/18-markov-chains/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/18-markov-chains/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/18-markov-chains/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • describe a random process with **states** and a **transition table** (each row adds up to 1)<br>• check the **Markov property** ("the future depends only on the present") on real weather data<br>• **simulate** a chain and compare its wet and dry spells with the real ones<br>• look **several steps ahead** and find the **long-run (stationary) distribution** in three ways<br>• build a character-level **text generator** from Shakespeare, a preview of language models |
| **Before you start** | [Lesson 10: Conditional probability and Bayes](../10-conditional-probability-bayes/), [Lesson 13: Discrete distributions](../13-discrete-distributions/) (the geometric distribution) and [Lesson 17: Monte Carlo simulation](../17-monte-carlo-simulation/) |
| **Time** | about 140 minutes (lesson 55, playground 35, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The Seattle weather data (50 KB) and the Shakespeare text (1.1 MB) download in seconds, each with an offline fallback |

## The picture

![Three strips of wet and dry days over a year. The real year and the simulated Markov chain have long wet and dry spells; independent coin flips switch far more often.](images/weather-with-memory.png)

*Real weather comes in spells. A Markov chain, which remembers only yesterday, reproduces them; coin flips don't.*

## Why it matters

Many random processes have a short memory: tomorrow's weather depends mostly on today's, the next letter of a word on the last few letters, a web surfer's next page on the current page. A **Markov chain** models exactly that, with one table of probabilities. It's the foundation of **reinforcement learning** (Markov decision processes), the simplest **language model** (predict the next character from the last few), Google's **PageRank**, and **Markov chain Monte Carlo**, the workhorse of Bayesian statistics.

## Intuition

```
  today → tomorrow       dry     wet          (Seattle, 2012-2015)
  dry                   0.756   0.244        each ROW adds up to 1
  wet                   0.327   0.673

  wet today → wet in 2 days:  0.673 × 0.673 + 0.327 × 0.244 = 0.532
  a week ahead:               0.43, whatever today is   (the chain forgets)
  long run:                   0.244 / (0.244 + 0.327) = 0.427  (real share of wet days: 0.426)
```

**Today shifts tomorrow a lot** (0.24 or 0.67 instead of the usual 0.43), but the effect fades day by day: after about a week, the chain has forgotten where it started and settles on its **stationary distribution**.

## Definitions

| Term | Definition |
|---|---|
| **state** | one of the situations the process can be in (dry, wet; a page; the last few characters) |
| **transition probability** | P(next state \| current state) |
| **transition table** (matrix) | all transition probabilities; row = current state, column = next state; each row adds up to 1 |
| **Markov property** | the next state depends only on the current state, not on the earlier history |
| **stationary distribution** | probabilities that one more step leaves unchanged; the long-run share of time in each state |
| **absorbing state** | a state you can never leave (game over, broke, finished) |
| **time-homogeneous** | the transition table is the same at every step (no seasons, no trends) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| P(wet tomorrow) in Seattle, after a dry day / after a wet day | 0.244 / 0.673 (overall share of wet days 0.426) |
| does yesterday matter, given today? | barely after a wet day (0.657 vs 0.680); yes after a dry day (0.187 vs 0.417): the seasons |
| average wet / dry spell | 3.05 / 4.09 days, matched by the chain; but 42% of real dry spells last one day vs 24% predicted |
| long-run share of wet days | 0.4267 by iterating, simulating and the balance formula; real 0.4264 |
| dry / light / heavy rain | long run 57% / 25% / 18%; heavy-rain days come back every 1 / 0.18 = 5.6 days |
| text generator with memory 1 / 3 / 8 characters | letter soup / real words and the layout of a play / 72% of 12-character pieces copied from Shakespeare |

<details>
<summary><strong>Optional deep dive: the maths behind the long run</strong></summary>

### Matrix form

Write the probabilities of each state as a row vector p and the transition table as a matrix P. One step ahead is p P; n steps ahead is p Pⁿ. The stationary distribution π solves π P = π, with the entries of π adding up to 1: π is a left eigenvector of P with eigenvalue 1 ([M02 linear algebra](../../02-linear-algebra/) covers eigenvectors).

### When does a chain settle?

A finite chain has a single stationary distribution, reached from any start, when it is **irreducible** (every state can reach every other) and **aperiodic** (no fixed rhythm). How fast it forgets depends on the second-largest eigenvalue of P. For two states that's 1 − a − b, where a = P(dry → wet) and b = P(wet → dry); for Seattle it's 0.43, so the gap between two forecasts shrinks by a factor 0.43 a day.

### Detailed balance and MCMC

If π(i) P(i → j) = π(j) P(j → i) for every pair of states, π is stationary. Markov chain Monte Carlo (the Metropolis-Hastings algorithm) builds transition probabilities that satisfy this for a target distribution π, so running the chain produces samples from π ([Lesson 29](../29-intro-bayesian-inference/)).

### Absorbing chains

With absorbing states, the quantities of interest are the probability of ending in each one and the expected time to get there. They solve small systems of linear equations: for example the gambler's-ruin formulas in the playground, or the 9.50 expected turns of the board game in exercise 4.

</details>

## Summary

- A **Markov chain** moves between states; the chance of each next state depends only on the current one. Fit its **transition table** by counting consecutive pairs and dividing each **row** by its total.
- **Simulate** by drawing each next state from the current row. **Look ahead** with the law of total probability, one step at a time (the same as `probs @ table`).
- Most chains **forget their start** and settle on a **stationary distribution**: iterate, simulate, or use the balance equation. A state's average return time is 1 / its long-run share.
- **Test the Markov assumption** on data: Seattle's rain fits day to day, but the seasons change the table, and single dry days between rainy ones don't fit a single "dry" state.
- A **character-level Markov chain** is a tiny language model. More memory writes better text but needs far more data; on held-out text, 4 characters of memory is best, and longer memories overfit.

## Further reading

- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press, chapter 11 (Markov chains). Free online at [stat110.net](https://stat110.net).
- B. Hayes (2013), "First Links in the Markov Chain", *American Scientist* 101(2). The story of Markov's 1913 count of vowels and consonants in *Eugene Onegin*.
- S. Brin and L. Page (1998), "The anatomy of a large-scale hypertextual Web search engine", *Computer Networks and ISDN Systems* 30. PageRank.
- C. E. Shannon (1948), "A Mathematical Theory of Communication", *Bell System Technical Journal* 27. Section 3 generates English text from letter and word chains, as in this lesson.
- R. S. Sutton and A. G. Barto (2018), *Reinforcement Learning: An Introduction*, 2nd edition, MIT Press, chapter 3 (finite Markov decision processes). Free online.
- Data: [Seattle weather 2012-2015](https://github.com/vega/vega-datasets) (NOAA records, via the vega-datasets collection, BSD-3 licence) and [tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) (A. Karpathy's char-rnn repository; the plays are public domain).

## Navigation

← Previous: [M01-17 Monte Carlo simulation](../17-monte-carlo-simulation/) · Next: [M01-19 Entropy, cross-entropy and KL divergence](../19-entropy-cross-entropy-kl/) →
