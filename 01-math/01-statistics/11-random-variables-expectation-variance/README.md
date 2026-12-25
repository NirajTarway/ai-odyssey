# Random variables, expectation and variance

*M01 Statistics & Probability · Part 1: Math · Lesson 11 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/11-random-variables-expectation-variance/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/11-random-variables-expectation-variance/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/11-random-variables-expectation-variance/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/11-random-variables-expectation-variance/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell discrete from continuous random variables<br>• describe them with a PMF, a PDF and a CDF<br>• compute expected values and variances, and read them as long-run averages<br>• use linearity of expectation (including the indicator trick) and the rules for variances of sums<br>• explain why averaging independent values shrinks the spread like 1/√n, and why ensembles need diverse models |
| **Before you start** | [Lesson 9: Probability basics](../09-probability-basics-sets-counting/) and [Lesson 10: Conditional probability](../10-conditional-probability-bayes/). Lessons 2-3 (mean, variance and SD of data) help |
| **Time** | about 120 minutes (lesson 50, playground 30, exercises 40) |
| **Compute** | any laptop or free Google Colab, no GPU, no downloads: dice are simulated and the tips data is bundled with Plotly |

## The picture

![Line of the running average of die rolls on a log axis: it swings between 2.5 and 6 at first, then settles on 3.5.](images/average-settles.png)

*No single roll gives 3.5, but the average of many does. That's what an expected value is.*

## Why it matters

Lessons 1-8 described data we already had: its mean, its spread. A **random variable** describes a number we **haven't seen yet**: tomorrow's sales, the next roll, a model's error on a new example. Its expected value and variance are the mean and spread of that future.

- **Decisions:** a bet on red at roulette has an expected value of −1/37 euros: any single bet can win, but thousands of bets lose about 2.7 cents each. Casinos and insurers live on expected values.
- **Risk:** two choices with the same expected value can have very different variances. Investors split their money between assets that don't move together to lower the risk without lowering the expected return.
- **Machine learning:** a loss function is an expected value; averaging many models (ensembles, random forests) reduces the variance of predictions, but only as far as their errors are independent.

## Intuition

**A random variable turns outcomes into numbers.** Roll two dice: the outcome is a pair like (3, 5); the sum S = 8, the larger value M = 5 and the number of sixes K = 0 are three random variables on the same outcome.

**The expected value is a balance point.** Put a weight p(x) at each value x on a ruler; E[X] is where the ruler balances. It needn't be a possible value (a die's is 3.5), and it's what averages of many draws settle to.

**Spread adds up slower than you think.** Add n independent values and the **variances** add, so the SD grows only like √n. Divide by n for the average, and its SD **shrinks** like 1/√n:

```
  values averaged     1      4      16     64     100
  SD of the average   σ     σ/2    σ/4    σ/8    σ/10
```

## Definitions

| Term | Definition |
|---|---|
| **random variable** | a number determined by the outcome of a random experiment |
| **discrete / continuous** | values that can be listed (counts) / any value in a range (measurements) |
| **PMF** p(x) | P(X = x) for a discrete variable; the values add up to 1 |
| **PDF** f(x) | for a continuous variable: probabilities are **areas** under f; f(x) itself is probability per unit and can exceed 1 |
| **CDF** F(x) | P(X ≤ x), for both kinds; P(a < X ≤ b) = F(b) − F(a) |
| **expected value** E[X] | Σ x p(x): the probability-weighted average, the long-run average of many draws |
| **variance** Var(X) | E[(X − μ)²] = E[X²] − μ²; **SD** = √Var, in the units of X |
| **indicator** | a variable that is 1 if an event happens and 0 if not; its expected value is the event's probability |
| **independent random variables** | knowing one tells you nothing about the other |

### The rules

| Rule | Formula | Holds when |
|---|---|---|
| shift and scale | E[aX + b] = a E[X] + b;  Var(aX + b) = a² Var(X) | always |
| linearity | E[X + Y] = E[X] + E[Y] | **always**, even for dependent X and Y |
| variance of a sum | Var(X + Y) = Var(X) + Var(Y) + 2 Cov(X, Y) | always; the Cov term is 0 for independent X, Y |
| variance of a difference | Var(X − Y) = Var(X) + Var(Y) − 2 Cov(X, Y) | always |
| average of n independent values | E = μ;  SD = σ / √n | independent, same distribution |
| average with pairwise correlation ρ | SD = σ √(ρ + (1 − ρ)/n), never below σ√ρ | equal variances and correlations |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| one fair die | E = 3.5, Var = 35/12 ≈ 2.917, SD ≈ 1.708 |
| two independent dice vs one die doubled | both mean 7; Var 5.83 vs 11.67 |
| tips: Var(bill) + Var(tip) vs Var(bill + tip) | 80.83 vs 97.41 (the difference is 2 Cov = 16.58) |
| expected number of sixes in 10 rolls | 10/6 ≈ 1.67, by indicators |
| average of 100 model errors, SD 1 each | 0.10 if independent; 0.55 with correlation 0.3 |

<details>
<summary><strong>Optional deep dive: E[g(X)], the laws of total expectation and variance</strong></summary>

### Expected value of a function

For any function g, E[g(X)] = Σ g(x) p(x). But usually **E[g(X)] ≠ g(E[X])**: for a die, E[X²] = 91/6 ≈ 15.17 while (E[X])² = 12.25. The difference is exactly the variance. (Jensen's inequality says that for a convex g, like x² or eˣ, E[g(X)] ≥ g(E[X]).)

### The law of total expectation

E[X] = Σ P(Bᵢ) E[X | Bᵢ]: the overall mean is a weighted average of group means. In the tips data, 0.721 × 3.103 (dinner) + 0.279 × 2.728 (lunch) = 2.998, the overall mean tip (challenge, question 1).

### The law of total variance

Var(X) = E[Var(X | B)] + Var(E[X | B]): the spread **within** groups plus the spread **between** group means. In the challenge, a shift's total varies both because tips vary (within) and because the number of tables varies (between), which is why a random number of tables almost doubles the SD. The same decomposition underlies ANOVA ([Lesson 24](../24-t-tests-chi-square-anova/)).

### Continuous versions

For a continuous variable, sums become integrals: E[X] = ∫ x f(x) dx and Var(X) = ∫ (x − μ)² f(x) dx. Every rule in this lesson holds unchanged. The named distributions with their means and variances come in [Lesson 13](../13-discrete-distributions/) and [Lesson 14](../14-continuous-distributions/).

</details>

## Summary

- A **random variable** gives a number to each outcome. Discrete ones have a **PMF**, continuous ones a **PDF** (probabilities are areas); both have a **CDF**.
- **E[X] = Σ x p(x)** is the long-run average; **Var(X) = E[(X − μ)²]** the long-run squared spread; SD = √Var.
- **Linearity:** E[aX + b] = aE[X] + b and E[X + Y] = E[X] + E[Y], always. Write counts as sums of indicators.
- **Variances add for independent variables**, for sums **and** differences; otherwise add 2 Cov.
- **Averages:** SD σ/√n for independent values, never below σ√ρ for correlated ones. Diverse models make better ensembles.

## Further reading

- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press, chapters 3-4 (random variables, expectation, indicators). Free online at [stat110.net](https://stat110.net).
- L. Breiman (2001), "Random Forests", *Machine Learning* 45: 5–32. Section 2 shows that a forest's error depends on the trees' strength and their correlation.
- H. Markowitz (1952), "Portfolio Selection", *The Journal of Finance* 7(1): 77–91. Diversification as the variance of a sum (exercise 4).
- [Seeing Theory: Probability Distributions](https://seeing-theory.brown.edu/probability-distributions/), Brown University. Interactive PMFs, PDFs and CDFs.

## Navigation

← Previous: [M01-10 Conditional probability and Bayes](../10-conditional-probability-bayes/) · Next: [M01-12 Joint, marginal and conditional distributions](../12-joint-marginal-conditional/) →
