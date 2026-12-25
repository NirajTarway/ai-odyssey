# Minima, maxima and convexity

*M03 Calculus & Optimization · Part 1: Math · Lesson 6 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/06-minima-maxima-convexity/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/06-minima-maxima-convexity/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/06-minima-maxima-convexity/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/06-minima-maxima-convexity/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see **training as minimisation**: finding the weights with the lowest loss<br>• find **critical points** (f′ = 0 or ∇f = 0) and classify them with the **second derivative** (and D = f_xx f_yy − f_xy² in 2D)<br>• tell **local** from **global** minima, and see how the starting point decides which one an optimiser finds<br>• recognise **saddles**, the flat points that are neither minima nor maxima<br>• recognise **convex** functions, where every local minimum is global, and see that linear regression's loss is convex while a neural network's isn't |
| **Before you start** | [Lesson 4: Partial derivatives and gradients](../04-partial-derivatives-gradients/) |
| **Time** | about 150 minutes (lesson 55, playground 45, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU and no downloads (example functions plus the tips data bundled with Plotly) |

## The picture

![Three 3D surfaces that are flat at the centre: a bowl, a dome and a saddle.](images/bowl-dome-saddle.png)

*The slope is zero at the centre of all three, but only the bowl is a minimum. A flat spot isn't always the bottom.*

## Why it matters

Fitting a model means finding the weights where its loss is lowest. Calculus tells us where to look: at points where the slope is zero. But a zero slope can also mean a maximum or a saddle, and a minimum can be only the lowest point nearby, not overall. Whether we can trust the answer depends on the shape of the loss: for **convex** losses (linear and logistic regression, ridge, lasso) any minimum is the best one, while for neural networks the result depends on where training starts. This lesson builds the vocabulary for the optimisers of Lessons 7 and 8.

## Intuition

```
  f'(x) = 0 at every flat point; the bend f''(x) says which kind:

    local max (cap, f'' < 0)                        saddle (2D): up one way, down the other
        .-.                                              \   up   /
       /   \        local min                        down  \  /  down
  \   /     \      .-'                                     /  \
   \_/       \___.'          <- global min is the         /  up  \
   global min                   lowest of all the local ones

  convex: every chord lies above the curve  ->  one valley, any local minimum is global
```

**A zero slope is a candidate, not an answer.** Check the bend, the neighbours and the boundaries.

## Definitions

| Term | Definition |
|---|---|
| **critical point** | a point where f′ = 0 (one variable) or ∇f = 0 (several) |
| **local minimum / maximum** | the lowest / highest value in some neighbourhood |
| **global minimum / maximum** | the lowest / highest value over the whole domain (it may not exist) |
| **second-derivative test** | at a critical point, f″ > 0 means a minimum, f″ < 0 a maximum, f″ = 0 inconclusive |
| **saddle point** | a critical point that is a minimum along some directions and a maximum along others |
| **D (two-variable test)** | D = f_xx f_yy − f_xy²: D > 0 a minimum (f_xx > 0) or maximum (f_xx < 0); D < 0 a saddle; D = 0 inconclusive |
| **basin of attraction** | the set of starting points from which an optimiser ends in a given minimum |
| **convex function** | one whose chords never dip below its graph; for smooth functions f″ ≥ 0 (or a Hessian with no negative eigenvalues) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| critical points of x⁴ − 4x² + x | minima at −1.473 (global, f = −5.444) and 1.347 (f = −2.619); maximum at 0.126 |
| x³ and x⁴ at 0 | both have f′ = f″ = 0; x³ is not an extremum, x⁴ is a minimum |
| sin 3x + 0.1x² on [−6, 6] from 241 starts | six local minima; only 19% of starts find the global one (x = −0.512) |
| x³ − 3x + y² | minimum at (1, 0) (D = 12), saddle at (−1, 0) (D = −12), no global minimum |
| tips MSE Hessian eigenvalues | 0.335 and 942.5, both positive: convex |
| tiny network tip = w₂ tanh(w₁ bill / 10) | two mirror-image minima, loss 1.068; halfway between them 10.9: not convex |
| challenge: Rastrigin from 1,000 random starts | 0.8% reach the global minimum; 373 starts needed for 95%; differential evolution finds it in 2,163 evaluations |

<details>
<summary><strong>Optional deep dive: why convexity guarantees a global minimum, and saddles in high dimensions</strong></summary>

### Local is global for convex functions

Suppose x* is a local minimum of a convex f, and some other point y had f(y) < f(x*). The chord condition says that on the segment from x* to y, f(λy + (1 − λ)x*) ≤ λ f(y) + (1 − λ) f(x*) < f(x*) for every λ > 0, however small. So there are points arbitrarily close to x* with lower values, contradicting "local minimum". Hence no such y exists.

### Strict convexity and uniqueness

If the chord lies strictly above the graph (for smooth functions, f″ > 0 or a positive definite Hessian), the minimum is also unique. Linear regression's loss is strictly convex unless two features are perfectly collinear (M02-05), in which case a whole line of weights is equally good: a flat valley floor.

### Saddles outnumber minima in high dimensions

At a critical point of a function of d variables, the Hessian has d eigenvalues. For a minimum they must all be positive. If each sign were a coin toss, the chance of a minimum would be 2⁻ᵈ: for a network with a million weights, almost every critical point is a saddle. Research on neural-network losses (Dauphin et al., 2014) supports this picture, and it's one reason optimisers with momentum or noise (Lesson 8) work well: they don't stop at saddles.

</details>

## Summary

- Minima and maxima of smooth functions sit at **critical points**: f′ = 0, or ∇f = 0.
- **f″ > 0: minimum; f″ < 0: maximum.** In 2D use D = f_xx f_yy − f_xy²: D < 0 is a **saddle**.
- **Local vs global**: optimisers find the minimum of the basin they start in; check the endpoints of a closed interval too.
- **Convex** functions (chords above the graph) have no bad valleys: every local minimum is global.
- Linear and logistic regression have **convex** losses; neural networks don't, so their training depends on the start.

## Further reading

- 3Blue1Brown, [*Neural networks*](https://www.3blue1brown.com/topics/neural-networks), chapter 2: "Gradient descent, how neural networks learn" (video, local minima and the cost landscape).
- S. Boyd and L. Vandenberghe (2004), [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/), Cambridge University Press, chapter 3 (convex functions; free PDF).
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/), Cambridge University Press, section 7.3 (convex optimisation).
- Y. Dauphin et al. (2014), "Identifying and attacking the saddle point problem in high-dimensional non-convex optimization", *NeurIPS*.
- Data: restaurant tips (Bryant and Smith, 1995), bundled with Plotly.

## Navigation

← Previous: [M03-05 Integrals as area](../05-integrals-area/) · Next: [M03-07 Gradient descent](../07-gradient-descent/) →
