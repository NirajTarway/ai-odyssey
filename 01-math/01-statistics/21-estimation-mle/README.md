# Estimation: bias, variance and maximum likelihood

*M01 Statistics & Probability · Part 1: Math · Lesson 21 of 29*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/21-estimation-mle/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/21-estimation-mle/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/21-estimation-mle/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/01-statistics/21-estimation-mle/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell an **estimator** (a recipe) from an **estimate** (its result) and a **parameter** (the truth)<br>• judge estimators by **bias**, **variance** and **MSE = bias² + variance**, and see when a little bias helps<br>• explain why the sample variance divides by **n − 1**<br>• write a **likelihood function** and find **maximum likelihood estimates** for a coin, a Poisson rate and a normal, by formula and by optimiser<br>• connect the **negative log-likelihood** to the **cross-entropy loss** that trains classifiers and language models |
| **Before you start** | [Lesson 3: Spread](../03-spread-variance-std-iqr/), [Lesson 13: Discrete distributions](../13-discrete-distributions/), [Lesson 19: Entropy and cross-entropy](../19-entropy-cross-entropy-kl/) (optional) and [Lesson 20: Sampling](../20-sampling-sampling-distributions/) |
| **Time** | about 150 minutes (lesson 60, playground 35, exercises 55) |
| **Compute** | any laptop or free Google Colab, no GPU. Wikipedia page views, earthquakes, the census and the penguins download in seconds, each with an offline fallback; the tips data is bundled with Plotly |

## The picture

![Left: the number of heads predicted by p = 0.70, with the observed 7 highlighted. Right: the likelihood curve, highest at p = 0.7.](images/likelihood-of-7-heads.png)

*You see 7 heads in 10 flips. Which p makes that least surprising? The peak of the curve is the maximum likelihood estimate.*

## Why it matters

Training a machine learning model is estimation: the weights are parameters, the training data are a sample, and the training algorithm is an estimator. Almost every loss function is a **negative log-likelihood**: log loss for classifiers, squared error for regression, the next-token loss of language models. This lesson shows where those losses come from, why minimising them gives sensible answers, and why an estimator with a little bias (a regularised model) can beat an unbiased one.

## Intuition

```
  data (fixed)  ──►  likelihood L(θ) = P(data | θ), one value for every candidate θ
                          │  take logs: products become sums
                          ▼
                     log L(θ)  ──►  the MLE: the θ at the top of the hill
                                    coin: share of heads · Poisson: average count · normal: mean and SD (divisor n)

  judging a recipe over many samples:   MSE  =  bias²  +  variance
                                              (aim off)   (scatter)
```

**The likelihood explorer:** 7 heads in 10 flips make the data most probable at p = 0.7 (L = 0.0022), but a fair coin still gets L = 0.0010: ten flips can't settle the question.

## Definitions

| Term | Definition |
|---|---|
| **estimator / estimate** | a rule that turns a sample into a number / the number it gives for one sample |
| **bias** | average estimate − true value |
| **variance** (of an estimator) | how much the estimates scatter around their own average |
| **mean squared error (MSE)** | average (estimate − truth)² = bias² + variance |
| **shrinkage** | pulling estimates towards a fixed value or a common average: adds bias, removes variance |
| **likelihood** L(θ) | the probability (or density) of the observed data, as a function of the parameter θ |
| **log-likelihood / NLL** | log L(θ), a sum over observations / its negative, the quantity optimisers minimise |
| **maximum likelihood estimate (MLE)** | the θ that maximises L(θ) |
| **overdispersion** | count data more variable than a Poisson allows (variance > mean) |
| **consistency** | an estimator's tendency to the true value as n grows |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| best estimator of the centre with n = 10 (MSE) | normal: the mean (0.100; median 0.138); flat: the midrange (0.015); heavy tails: the median or trimmed mean (0.18 vs 0.30 for the mean) |
| variance of samples of 5: average estimate with divisor n − 1 / n / n + 1 | 1.00 / 0.80 / 0.67; MSE 0.50 / 0.36 / 0.33 |
| Wikipedia views of "Ladislaus Bortkiewicz" (2024) | Poisson MLE λ = 15.6 a day, but variance 30.6: a negative binomial fits far better (log-likelihood −1,130 vs −1,178) |
| 244 restaurant bills | normal MLE μ = 19.79, σ = 8.884 (divisor n); log-normal fits better (−850 vs −879) |
| SD of the MLE of p from 50 flips with p = 0.3 | 0.065, as √(p(1 − p)/n) predicts |

<details>
<summary><strong>Optional deep dive: the maths behind the MLE</strong></summary>

### Finding the maximum with calculus

At the top of the log-likelihood the slope is zero. For k heads in n flips, d/dp [k log p + (n − k) log(1 − p)] = k/p − (n − k)/(1 − p) = 0 gives p̂ = k/n. For a Poisson, d/dλ Σ(kᵢ log λ − λ) = Σkᵢ/λ − n = 0 gives λ̂ = x̄. For a normal, the same steps give μ̂ = x̄ and σ̂² = (1/n)Σ(xᵢ − x̄)². ([M03 Calculus](../../03-calculus/) covers derivatives.)

### Why dividing by n − 1 is unbiased

Σ(xᵢ − x̄)² = Σ(xᵢ − μ)² − n(x̄ − μ)². Taking averages: E[Σ(xᵢ − μ)²] = nσ² and E[n(x̄ − μ)²] = n · σ²/n = σ², so E[Σ(xᵢ − x̄)²] = (n − 1)σ².

### Fisher information and the standard error

The curvature of the log-likelihood at its peak measures how sharply the data pin down θ. For large n, the MLE is approximately normal with variance 1/I(θ), where I(θ) is the *Fisher information*: minus the expected second derivative of the log-likelihood. For a coin, I(p) = n/(p(1 − p)), which gives the familiar SE √(p(1 − p)/n). No unbiased estimator can do better than 1/I(θ) (the *Cramér-Rao bound*).

### Least squares is maximum likelihood

If y = f(x) + noise with normal noise of fixed σ, the log-likelihood is −Σ(yᵢ − f(xᵢ))²/(2σ²) + constant: maximising it is minimising the sum of squared errors. That's why linear regression uses least squares ([M08-01](../../../03-machine-learning/08-supervised/01-linear-regression/)).

</details>

## Summary

- An **estimator** is judged by its sampling distribution: **MSE = bias² + variance**. The best one depends on the population, and a small bias can buy a big cut in variance (**shrinkage**, the idea behind regularisation).
- The sample variance divides by **n − 1** to be unbiased; the MLE divides by n.
- The **likelihood** is the probability of the data as a function of the parameters; the **MLE** maximises it. Formulas exist for simple models (share, average, mean and SD); optimisers handle the rest.
- Minimising the **negative log-likelihood** is minimising **cross-entropy**: the loss of logistic regression, neural network classifiers and language models.
- MLEs get the right answer with enough data and are approximately normal with a standard error read from the likelihood's curvature. With little data they can be overconfident: check the model, and smooth or shrink when samples are small.

## Further reading

- L. Wasserman (2004), *All of Statistics*, Springer, chapters 6 and 9. Estimators, MSE and maximum likelihood, concisely.
- B. Efron and C. Morris (1977), "Stein's paradox in statistics", *Scientific American* 236(5). Why shrinking estimates towards each other can beat estimating each one separately.
- R. Ruggles and H. Brodie (1947), "An empirical approach to economic intelligence in World War II", *Journal of the American Statistical Association* 42. The German tank problem from the people who solved it.
- J. Aldrich (1997), "R. A. Fisher and the making of maximum likelihood 1912-1922", *Statistical Science* 12(3). The history of the idea.
- Data: [Wikimedia pageviews API](https://wikitech.wikimedia.org/wiki/Analytics/AQS/Pageviews) (CC0), the tips data bundled with Plotly, the [USGS earthquake catalogue](https://earthquake.usgs.gov/earthquakes/search/) (public domain), the [UCI Adult data set](https://archive.ics.uci.edu/dataset/2/adult) (CC BY 4.0) and [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) (CC0).

## Navigation

← Previous: [M01-20 Sampling and sampling distributions](../20-sampling-sampling-distributions/) · Next: [M01-22 Confidence intervals](../22-confidence-intervals/) →
