# Monte Carlo simulation

*M01 Statistics & Probability · Part 1: Math · Lesson 17 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/17-monte-carlo-simulation/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/17-monte-carlo-simulation/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/17-monte-carlo-simulation/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/17-monte-carlo-simulation/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • answer probability questions by **simulating** instead of calculating<br>• estimate **π** with random points, and see the error shrink like **1/√n**<br>• put an **error bar** on any simulated answer<br>• simulate the **birthday problem** with real US birthdays, a **coffee-shop queue** and **30 years of savings**<br>• judge **when simulation beats formulas**, and why **rare events** need huge simulations |
| **Before you start** | [Lesson 9: Probability basics](../09-probability-basics-sets-counting/), [Lesson 13: Discrete distributions](../13-discrete-distributions/) and [Lesson 16: LLN and CLT](../16-lln-and-clt/) (the standard error σ/√n) |
| **Time** | about 140 minutes (lesson 55, playground 35, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. The birthday data (0.1 MB) and the S&P 500 returns download in seconds, each with an offline fallback |

## The picture

![2,000 random points in a square with a quarter circle. The share inside, 0.786, times 4 gives 3.146, close to π.](images/pi-from-random-points.png)

*Throw random points at a square, count, multiply by 4: an estimate of π without any geometry.*

## Why it matters

Most real questions have no neat formula: "how long will customers wait?", "will my savings last?", "which strategy wins more often?". **Monte Carlo simulation** answers them the same way every time: simulate the random process many times, check what happened, average. Thanks to the law of large numbers the answer converges, and thanks to the CLT it comes with its own error bar. The same idea runs through machine learning: reinforcement learning, Bayesian sampling (MCMC), the bootstrap and stochastic gradient descent.

## Intuition

```
  question           P(two dice add up to 7)?
  simulate           roll two dice 100,000 times
  check              was the sum 7?        (1 or 0 each time)
  average            share of 7s = 0.1675  (exact 1/6 = 0.1667)
  error bar          ± 1.96 × s/√n = ± 0.0023
```

**A probability is an average of 0s and 1s**, so everything from Lesson 16 applies: more simulations, smaller error, but only like 1/√n. Each extra correct digit costs 100 times more simulations.

## Definitions

| Term | Definition |
|---|---|
| **Monte Carlo simulation** | estimating a quantity by averaging over many random simulations |
| **Monte Carlo standard error** | s/√n, where s is the SD of the simulated values; report estimate ± 1.96 s/√n |
| **seed** | the starting value of a random number generator; the same seed gives the same "random" numbers |
| **bootstrapping** | simulating by drawing at random, with replacement, from real data (here, historical monthly returns) |
| **relative error** | standard error ÷ the quantity; for a probability p, about √((1 − p)/(n p)) |
| **importance sampling** | simulating from a distribution where a rare event is common, then reweighting |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| π from 1,000,000 random points | 3.140 ± 0.003 |
| the birthday problem, 23 people | 0.507 (formula); 0.509 with real US birthday odds |
| how many people for a 50% chance that three share a birthday | about 88 |
| coffee shop, 20 customers an hour, one barista at 2.5 minutes | average wait 12.6 minutes (formula 12.5); 44% wait over 10 minutes; a second barista: 0.5 minutes |
| saving 500 dollars a month for 30 years in the S&P 500 | paid in 180,000; median 1.32 million; 90% of futures between 0.49 and 3.8 million |
| P(Z > 4) ≈ 0.00003 with 10,000 normal draws | usually 0 hits: rare events need about 100/p simulations |

<details>
<summary><strong>Optional deep dive: making simulations more efficient</strong></summary>

### Why the error is σ/√n in any dimension

A Monte Carlo estimate is the average of n independent simulated values with SD σ, so its standard error is σ/√n whatever the problem's dimension. A grid with m points per dimension needs m^d points in d dimensions. That is why Monte Carlo wins for problems with many random inputs.

### Variance reduction

The error depends on σ as well as on n, so a lower σ gives the same accuracy with fewer simulations:

- **Averaging instead of hit-or-miss** (exercise 2): average f(x) rather than counting points under the curve.
- **Antithetic variables**: pair each draw u with 1 − u, so that errors partly cancel.
- **Control variates**: subtract a related quantity whose mean you know.
- **Importance sampling**: draw from a distribution g that makes the important region common, and weight each draw by f(x)/g(x). It is essential for rare events.

### Pseudo-random numbers

Computers produce **pseudo-random** numbers from a deterministic algorithm (NumPy's default is PCG64). They pass strict statistical tests and are reproducible from a seed, which is what simulations need.

</details>

## Summary

- **Monte Carlo** answers a probability question by simulating, checking and averaging.
- **The error is σ/√n**: report estimate ± 1.96 s/√n. Each extra digit costs 100 times more simulations.
- **Simulation handles what formulas can't**: real birthday odds, morning rushes, 360 months of random returns, game strategies, and whole distributions rather than averages.
- **Rare events need about 100/p simulations**, or a smarter method such as importance sampling.
- **Use a seed, test on a case with a known answer, and vary the assumptions**: a simulation is only as good as its model.

## Further reading

- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press. Free online at [stat110.net](https://stat110.net). Many of its examples can be checked by simulation.
- A. B. Owen (2013), *Monte Carlo theory, methods and examples*. A free online book on simulation and variance reduction, at [artowen.su.domains/mc](https://artowen.su.domains/mc/).
- T. W. Neller and C. G. M. Presser (2004), "Optimal Play of the Dice Game Pig", *The UMAP Journal* 25(1). The game of the challenge.
- R. S. Sutton and A. G. Barto (2018), *Reinforcement Learning: An Introduction*, 2nd edition, MIT Press, chapter 5 (Monte Carlo methods). Free online.
- Data: [US births 2000-2014](https://github.com/fivethirtyeight/data/tree/master/births) (Social Security Administration, via FiveThirtyEight) and the S&P 500 total return index via [Yahoo Finance](https://finance.yahoo.com/) (`yfinance`), with [FRED](https://fred.stlouisfed.org/series/SP500) as a fallback.

## Navigation

← Previous: [M01-16 Law of large numbers and the central limit theorem](../16-lln-and-clt/) · Next: [M01-18 Markov chains](../18-markov-chains/) →
