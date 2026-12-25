# Differentiation rules and the chain rule

*M03 Calculus & Optimization · Part 1: Math · Lesson 3 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/03-differentiation-rules-chain-rule/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/03-differentiation-rules-chain-rule/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/03-differentiation-rules-chain-rule/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/03-differentiation-rules-chain-rule/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • differentiate with the **power, sum, product and quotient** rules, and check every answer numerically<br>• use the **chain rule** ("rates multiply") on compositions like sigmoid(w · x + b)<br>• derive the sigmoid's slope **s(1 − s)** and see why deep sigmoid stacks learn slowly<br>• compute a neuron's slopes with a **forward and a backward pass**: a first taste of backpropagation<br>• optionally confirm results with **SymPy** |
| **Before you start** | [Lesson 2: Derivatives](../02-derivatives/) |
| **Time** | about 140 minutes (lesson 50, playground 40, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU and no downloads (no data in the lesson; the challenge uses Plotly's bundled iris data). SymPy is optional |

## The picture

![The S-shaped sigmoid curve and its slope, which peaks at 0.25 at x = 0 and is almost 0 beyond ±5.](images/sigmoid-and-slope.png)

*The sigmoid is never steeper than 0.25. Multiply many such slopes, as the chain rule does in a deep network, and almost nothing is left.*

## Why it matters

Numerical derivatives are approximate and slow: two loss evaluations per weight. Neural networks have millions of weights, so they rely instead on the rules of this lesson, applied automatically. One rule above all: the **chain rule**. A network is a long chain of simple steps, and backpropagation is nothing more than the chain rule applied along that chain, from the loss back to every weight. Understanding it also explains practical facts, such as why sigmoid networks stop learning when they get deep, and why classifiers are trained with log loss.

## Intuition

```
  rates multiply (gears):   x --×2--> u = 2x --×2u--> v = u² + 1 --×1/v--> y = log v

  at x = 0.5:   u = 1, v = 2      dy/dx = 2 × 2 × 0.5 = 2

  product rule (a growing rectangle):     (f g)' = f' g + f g'      (the tiny corner vanishes)

  a neuron:   w -> z = w·x + b -> a = sigmoid(z) -> L = (a - y)²
  backward:   dL/dw = 2(a - y) × a(1 - a) × x
```

**A zero anywhere in the chain stops the signal:** a flat sigmoid (a(1 − a) ≈ 0) or a dead ReLU blocks learning for everything before it.

## Definitions

| Term | Definition |
|---|---|
| **power rule** | (xⁿ)′ = n xⁿ⁻¹ for any power n, including roots (n = ½) and reciprocals (n = −1) |
| **sum and constant rules** | (f + g)′ = f′ + g′ and (c f)′ = c f′ |
| **product rule** | (f g)′ = f′ g + f g′ |
| **quotient rule** | (f / g)′ = (f′ g − f g′) / g² |
| **chain rule** | for y = f(g(x)): dy/dx = f′(g(x)) · g′(x), the product of the local rates |
| **forward pass / backward pass** | computing and storing each intermediate value; then multiplying local slopes from the loss back to each weight |
| **backpropagation** | the chain rule applied efficiently through a whole network (M11-03) |
| **vanishing gradient** | the slope of a long chain shrinking towards 0 because many local slopes are small |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| (3x⁴ − 2x² + 7x − 5)′ at x = 1.5 | 12x³ − 4x + 7 = 41.5 |
| (x² sin x)′ at x = 2 | 2x sin x + x² cos x = 1.9726 (multiplying the slopes gives −1.66: wrong) |
| (x / (1 + x²))′ | (1 − x²) / (1 + x²)², zero at x = 1 |
| slope of log((2x)² + 1) at x = 0.5 | 2 × 2 × 0.5 = 2 |
| slope of the sigmoid | s(1 − s), at most 0.25 |
| slope through 10 stacked sigmoids | about 4 × 10⁻⁷: a vanishing gradient |
| one neuron (x = 2, y = 1, w = 0.5, b = −1) | dL/dw = −1 × 0.25 × 2 = −0.5; dL/db = −0.25 |
| challenge: logistic regression's gradient | (p − y) · x: the sigmoid's slope cancels against the log loss |

<details>
<summary><strong>Optional deep dive: from the chain rule to automatic differentiation</strong></summary>

### Why the product rule has exactly two terms

(f g)(x + h) − (f g)(x) = [f(x + h) − f(x)] g(x + h) + f(x) [g(x + h) − g(x)]. Divide by h and let h → 0: the first bracket gives f′ g, the second f g′. The "corner" term is hidden in g(x + h) → g(x).

### Forward and reverse mode

Multiplying the local rates of a chain from the input end is **forward-mode** differentiation; multiplying from the output end is **reverse mode**. For a loss with one output and millions of weights, reverse mode gives all the slopes in one backward pass, at roughly the cost of a couple of forward passes. That's backpropagation, and it's what PyTorch, JAX and TensorFlow implement: every operation records its inputs on the forward pass and knows its own local derivative for the backward pass.

### Symbolic vs automatic vs numerical

SymPy manipulates formulas (symbolic differentiation): exact, but formulas can grow huge. Numerical differences (Lesson 2) are approximate. Automatic differentiation sits in between: it applies the rules to *numbers* as the program runs, giving exact slopes without ever building the formula.

### Inverse functions

If y = f(x) then x = f⁻¹(y) has slope 1 / f′(x). For example log is the inverse of exp, so (log y)′ = 1 / e^(log y) = 1 / y.

</details>

## Summary

- Blocks: (xⁿ)′ = n xⁿ⁻¹, (eˣ)′ = eˣ, (log x)′ = 1/x, (sin x)′ = cos x. Combine with the **sum**, **product** (f′g + fg′) and **quotient** ((f′g − fg′) / g²) rules.
- **Chain rule: rates multiply.** Evaluate each link's slope at its current input, and multiply.
- **Sigmoid′ = s(1 − s) ≤ 0.25**: stacks of sigmoids shrink gradients; ReLU (slope 1) and centred tanh do better.
- **Backpropagation** = forward pass (store values) + backward pass (multiply local slopes), reusing shared factors.
- **Always check** a hand-derived slope against a numerical one.

## Further reading

- 3Blue1Brown, [*Essence of calculus*](https://www.3blue1brown.com/topics/calculus), chapters 3 and 4: "Derivative formulas through geometry" and "Visualizing the chain rule and product rule" (videos).
- 3Blue1Brown, [*Neural networks*](https://www.3blue1brown.com/topics/neural-networks), chapter 4: "Backpropagation calculus" (video).
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/), Cambridge University Press, sections 5.1–5.2 and 5.6 (backpropagation and automatic differentiation).
- Data: Fisher's iris measurements (Fisher, 1936; Anderson, 1935), bundled with Plotly (challenge only).

## Navigation

← Previous: [M03-02 Derivatives as slope and rate of change](../02-derivatives/) · Next: [M03-04 Partial derivatives and gradients](../04-partial-derivatives-gradients/) →
