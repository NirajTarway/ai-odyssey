# Joint, marginal and conditional distributions

*M01 Statistics & Probability · Part 1: Math · Lesson 12 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/12-joint-marginal-conditional/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/12-joint-marginal-conditional/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/12-joint-marginal-conditional/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/12-joint-marginal-conditional/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • describe two random variables at once with a **joint distribution** (a table or a density)<br>• get each variable's **marginal distribution** by summing (or integrating) the other one out<br>• read **conditional distributions** off the joint, for discrete and continuous variables<br>• test **independence**: is the joint the product of the marginals?<br>• compute the covariance of random variables and use the **covariance matrix** |
| **Before you start** | [Lesson 10: Conditional probability](../10-conditional-probability-bayes/) and [Lesson 11: Random variables](../11-random-variables-expectation-variance/). [Lesson 7](../07-covariance-correlation/) (covariance of data) and [Lesson 8](../08-correlation-vs-causation/) (Simpson's paradox) help |
| **Time** | about 130 minutes (lesson 50, playground 35, exercises 45) |
| **Compute** | any laptop or free Google Colab, no GPU. The Titanic and penguin data download in a second (each with an offline fallback); the iris flowers are bundled with Plotly |

## The picture

![Contour map of petal length and width with two separate clusters, and a histogram of each variable on the edges.](images/joint-and-marginals.png)

*The map shows both variables together (joint); the histograms on the edges show each one alone (marginal).*

## Why it matters

Real data never comes one variable at a time. A passenger has a class **and** an outcome; a flower has a petal length **and** a width; an image has a million pixels that go together. The joint distribution is the full description of how variables vary **together**, and almost every question in machine learning is a question about it.

- **Prediction is conditioning:** a classifier estimates P(class | features); a regression model estimates E[y | x], the mean of a conditional distribution.
- **Independence assumptions make models workable:** naive Bayes assumes features are independent **within each class**; that turns one huge joint table into a few small ones.
- **Generative models learn joint distributions:** Gaussian mixtures, variational autoencoders and diffusion models all learn p(x) for many variables at once, and sample from it.

## Intuition

**The joint table holds everything.** Count every combination of two variables and divide by the total: that table answers every question about the two variables.

```
                  died     survived  │ P(class)
  first class     0.090    0.153     │ 0.242
  second class    0.109    0.098     │ 0.207
  third class     0.418    0.134     │ 0.551
  ───────────────────────────────────┼─────────
  P(survived)     0.616    0.384     │ 1
```

- **Marginal:** the totals in the margins (add up a row or a column).
- **Conditional:** one row (or column), divided by its total: P(survived | first class) = 0.153 / 0.242 = 0.63.
- **Independent:** every cell equals its row total × column total. Here 0.242 × 0.384 = 0.093, but the first-class/survived cell is 0.153, so class and survival are **dependent**.

For continuous variables, the table becomes a **density surface**: marginals are its shadows on the walls, conditionals are slices through it.

## Definitions

| Term | Definition |
|---|---|
| **joint distribution** p(x, y) | P(X = x and Y = y) for every pair of values; for continuous variables a joint density f(x, y), with probabilities as volumes |
| **marginal distribution** | the distribution of one variable alone: p_X(x) = Σ_y p(x, y) (or ∫ f(x, y) dy) |
| **conditional distribution** | p(y \| x) = p(x, y) / p_X(x): the distribution of Y among cases with X = x (needs p_X(x) > 0) |
| **conditional mean** E[Y \| X = x] | the mean of that conditional distribution; as a function of x, it is what regression estimates |
| **independent** | p(x, y) = p_X(x) p_Y(y) for **every** x and y; equivalently, every conditional of Y equals its marginal |
| **covariance** Cov(X, Y) | E[(X − μ_X)(Y − μ_Y)] = E[XY] − E[X]E[Y], computed from the joint |
| **covariance matrix** Σ | for many variables: variances on the diagonal, covariances off it; Var(wᵀX) = wᵀΣw |
| **conditionally independent given C** | independent within every group of C: p(x, y \| c) = p(x \| c) p(y \| c) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| Titanic: P(survived \| first class) vs P(survived \| third class) | 0.63 vs 0.24 |
| first-class survivors: expected under independence vs observed | 82.9 vs 136 |
| iris: correlation of petal length and width | 0.963 over all flowers; 0.31, 0.79, 0.32 within the three species |
| iris: sepal length vs sepal width | −0.11 overall; +0.75, +0.53, +0.46 within species (Simpson's paradox) |
| two dice: Cov(first die, sum) | 35/12 ≈ 2.917 = Var(first die) |
| X uniform on −1, 0, 1 and Y = X² | Cov = 0, yet Y is completely determined by X |

<details>
<summary><strong>Optional deep dive: the bivariate normal, conditional independence and the chi-square test</strong></summary>

### The bivariate normal

The most-used joint distribution has normal marginals and a correlation ρ. Its conditionals are normal too, with

E[Y | X = x] = μ_Y + ρ (σ_Y / σ_X)(x − μ_X)  and  SD(Y | X = x) = σ_Y √(1 − ρ²).

So the conditional mean is a **straight line** with the least-squares slope, and knowing X shrinks the SD of Y by the factor √(1 − ρ²) whatever x is. For the bivariate normal (and only in special cases like it), ρ = 0 **does** imply independence. Try it in section 7 of the playground.

### Conditional independence

Two variables can be dependent overall but independent within groups, or the other way round. Petal length and width have a correlation of 0.96 over all iris flowers, but most of it comes from differences **between** species. Naive Bayes ([M08-05](../../../03-machine-learning/08-supervised/05-naive-bayes/)) assumes conditional independence given the class; the challenge shows it can classify as well as the full joint, and better when the joint has too many empty cells.

### Is a difference "too big for chance"?

The lesson compares observed counts with the counts expected under independence. The **chi-square test of independence** turns that comparison into one number and a p-value: Σ (observed − expected)² / expected. It comes in [Lesson 24](../24-t-tests-chi-square-anova/).

### Why covariance matrices matter

A covariance matrix is always symmetric and **positive semi-definite** (wᵀΣw = Var(wᵀX) ≥ 0 for every w). Its eigenvectors are the directions of largest variance: the principal components of [PCA](../../../02-data-science/06-feature-engineering/06-pca-in-practice/).

</details>

## Summary

- The **joint distribution** describes two (or more) variables together; for discrete variables it is a table whose cells add up to 1.
- **Marginals** sum the other variable out; they lose the information about how the variables go together.
- **Conditionals** divide a row (or column) by its total: p(y | x) = p(x, y) / p_X(x). For continuous variables, they are rescaled slices of the joint density.
- **Independence** means the joint equals the product of the marginals in **every** cell. Independent ⇒ Cov = 0, but not the other way round.
- The **covariance matrix** collects all variances and covariances; the variance of any weighted sum is wᵀΣw.
- Trends can change sign **within groups** (Simpson's paradox): look at the joint with the grouping variable, not just the pair.

## Further reading

- J. K. Blitzstein and J. Hwang (2019), *Introduction to Probability*, 2nd edition, CRC Press, chapter 7 (joint distributions, covariance, the multivariate normal). Free online at [stat110.net](https://stat110.net).
- R. A. Fisher (1936), "The use of multiple measurements in taxonomic problems", *Annals of Eugenics* 7(2): 179–188. The original iris paper, which separates the species with a linear combination of the four measurements.
- K. B. Gorman, T. D. Williams and W. R. Fraser (2014), "Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus *Pygoscelis*)", *PLoS ONE* 9(3): e90081. The source of the Palmer Penguins data (challenge).
- K. P. Murphy (2022), *Probabilistic Machine Learning: An Introduction*, MIT Press, section 3.2 (the multivariate Gaussian) and section 9.3 (naive Bayes). Free online at [probml.github.io](https://probml.github.io/pml-book/book1.html).

## Navigation

← Previous: [M01-11 Random variables, expectation and variance](../11-random-variables-expectation-variance/) · Next: [M01-13 Discrete distributions](../13-discrete-distributions/) →
