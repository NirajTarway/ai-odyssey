# Gradient descent

*M03 Calculus & Optimization · Part 1: Math · Lesson 7 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/07-gradient-descent/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/07-gradient-descent/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/07-gradient-descent/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/07-gradient-descent/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • write the **update rule** θ ← θ − η ∇L and run it by hand and in code<br>• fit the tips regression line by gradient descent, and check it against least squares<br>• choose the **learning rate** η: too small crawls, too large zig-zags or **diverges**, and the limit is 2 / (largest curvature)<br>• see why **feature scaling** matters: the condition number decides how many steps you need<br>• decide **when to stop**, and meet learning-rate **schedules** |
| **Before you start** | [Lesson 6: Minima, maxima and convexity](../06-minima-maxima-convexity/) |
| **Time** | about 150 minutes (lesson 55, playground 45, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU and no downloads (example functions plus the tips and iris data bundled with Plotly) |

## The picture

![Left: paths of gradient descent on a loss map. Right: the loss per step. Three learning rates settle; the largest, 0.19, makes the loss explode.](images/learning-rates.png)

*The learning rate decides everything: too small is slow, a bit too large bounces from side to side, and larger still explodes.*

## Why it matters

Almost every model in machine learning, from logistic regression to large language models, is trained by some form of gradient descent: start with guessed weights, compute the gradient of the loss, take a small step downhill, repeat. Linear regression has a formula for its best weights; most models don't, so this loop is how they learn. Its one key setting, the learning rate, decides whether training crawls, races, or blows up, and its speed depends on how the features are scaled. Lesson 8 builds the faster variants (stochastic gradient descent, momentum, Adam) on this foundation.

## Intuition

```
  loss                                   the update:  θ_new = θ − η × gradient
   |\                                     gradient: which way is uphill, and how steep
   | \        .                           η (learning rate): how far to step
   |  \      /
   |   o    /       η too small:  o.o.o.o.o.o...      many tiny steps
   |    \  /        η just right: o . . o . o         a few good steps
   |     o/         η too large:  o  ->  <-  ->       zig-zag across the valley,
   |      *                                           or bigger and bigger: divergence
   +------------ θ
```

**Step downhill, a little at a time.** The slope tells you the direction; the learning rate tells you how far to trust it.

## Definitions

| Term | Definition |
|---|---|
| **gradient descent** | repeat θ ← θ − η ∇L(θ) from a starting guess until the loss stops improving |
| **learning rate (η)** | the step-size multiplier; the most important setting of the algorithm |
| **divergence** | the loss grows without limit because every step overshoots more than the last |
| **curvature / Hessian eigenvalue** | how sharply the loss bends in a direction; for a quadratic loss the safe rate is η < 2 / (largest curvature) |
| **condition number** | largest curvature ÷ smallest; large values mean a long, narrow valley and slow descent |
| **convergence / stopping rule** | stop when the gradient (or the change in loss) falls below a tolerance, or after a step budget |
| **learning-rate schedule** | a rate that changes during training, typically large first and smaller later |
| **backtracking line search** | choose each step by starting big and halving until the loss decreases enough (Armijo condition) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| x² from x = 4 with η = 0.1 / 0.45 / 0.9 / 1.0 / 1.05 | crawl (× 0.8) / fast (× 0.1) / oscillating convergence (× −0.8) / bounces forever / diverges |
| tips line by gradient descent (bill in $10s, η = 0.1, 300 steps) | w = 1.0503, b = 0.9202, loss 1.036019: the least-squares line |
| learning rates 0.01 / 0.05 / 0.15 / 0.19 after 100 steps | losses 1.051 / 1.037 / 1.036 / diverged (over 10¹⁰) |
| largest safe rate: bill in dollars / tens of dollars / standardised | 0.00212 / 0.180 / 1, with condition numbers 2,814 / 39 / 1 |
| stopping when the gradient is below 0.1 … 10⁻⁶ | 14 / 58 / 111 / 164 / 270 steps; the loss settles long before the weights |
| logistic regression on iris by gradient descent | boundary at petal width 1.632 cm, the same as `scipy.optimize` |
| challenge: backtracking vs fixed rate, three features | raw: 415 vs 8,199 steps; standardised: 6 vs 8 steps |

<details>
<summary><strong>Optional deep dive: why the limit is 2 / curvature, and how fast descent converges</strong></summary>

### One direction at a time

Near a minimum, a smooth loss looks like a quadratic bowl, L(θ) ≈ L* + ½ (θ − θ*)ᵀ H (θ − θ*), where H is the Hessian. Its gradient is H(θ − θ*), so one step gives

θ_new − θ* = (I − ηH)(θ − θ*).

Along an eigenvector of H with curvature λ, the error is multiplied by **1 − ηλ** at every step. It shrinks only if |1 − ηλ| < 1, that is **0 < η < 2/λ**. Every direction must shrink, so the limit is set by the largest curvature: η < 2/λ_max.

### The condition number sets the speed

The slowest direction has the smallest curvature, with factor 1 − ηλ_min. With the best single rate, η = 2/(λ_min + λ_max), every direction shrinks at least by the factor (κ − 1)/(κ + 1), where κ = λ_max/λ_min. With κ = 1 one step suffices; with κ = 2,814 (the bill in dollars) each step removes less than 0.1% of the error. That's why scaling the features, which brings κ towards 1, often speeds up training by orders of magnitude.

### Beyond quadratics

For convex losses with Lipschitz gradients the same rule of thumb holds (η ≤ 1/L guarantees the loss falls at every step). For non-convex losses like neural networks, gradient descent finds a local minimum or a saddle region, which is where the noise of stochastic gradients and momentum help (Lesson 8).

</details>

## Summary

- **Gradient descent**: θ ← θ − η ∇L, repeated. It needs only the gradient, so it works for models with no formula for the best weights.
- **The learning rate matters most**: too small crawls; too large zig-zags or **diverges**. The limit is η < 2 / (largest curvature).
- **Scale your features**: a large condition number means a narrow valley and many steps; standardising often fixes it.
- **Stop sensibly**: a gradient tolerance or a step budget; the loss settles before the weights do.
- **Schedules** (big steps first, small steps later) combine fast progress with settling down.

## Further reading

- 3Blue1Brown, [*Neural networks*](https://www.3blue1brown.com/topics/neural-networks), chapter 2: "Gradient descent, how neural networks learn" (video).
- G. Goh (2017), ["Why momentum really works"](https://distill.pub/2017/momentum/), *Distill* (interactive essay; its first half is about plain gradient descent and the condition number).
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/), Cambridge University Press, section 7.1 (optimisation using gradient descent).
- S. Boyd and L. Vandenberghe (2004), [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/), Cambridge University Press, section 9.3 (gradient descent) and 9.2 (backtracking line search).
- Data: restaurant tips (Bryant and Smith, 1995) and iris (Fisher, 1936), both bundled with Plotly.

## Navigation

← Previous: [M03-06 Minima, maxima and convexity](../06-minima-maxima-convexity/) · Next: [M03-08 Stochastic gradient descent, momentum and Adam](../08-sgd-momentum-adam/) →
