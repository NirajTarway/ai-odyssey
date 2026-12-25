# Functions, limits, continuity (intuition)

*M03 Calculus & Optimization · Part 1: Math · Lesson 1 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/01-functions-limits-continuity/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/01-functions-limits-continuity/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/01-functions-limits-continuity/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/01-functions-limits-continuity/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • see a **function** as an input → output machine, write it in NumPy, and spot inputs outside its **domain**<br>• recognise the six shapes of machine learning: linear, quadratic, exponential, log, sigmoid, ReLU<br>• **zoom in** on a curve until it looks straight (the idea behind derivatives), and see why corners never do<br>• estimate **limits** from tables of values, from both sides, without being fooled by floating point<br>• tell **continuous** functions from ones with holes, jumps and blow-ups, and **smooth** ones from ones with corners |
| **Before you start** | [M02 Linear Algebra](../../02-linear-algebra/), especially [Lesson 9: NumPy pitfalls](../../02-linear-algebra/09-linear-algebra-in-numpy/). No calculus is assumed |
| **Time** | about 130 minutes (lesson 45, playground 40, exercises 45) |
| **Compute** | any laptop or free Google Colab, no GPU and no downloads (example functions; the challenge uses Plotly's bundled iris data). SymPy is optional |

## The picture

![The curve y = x² around (1, 1) in four windows, from ±1 down to ±0.001: it looks straighter each time.](images/zooming-in.png)

*Zoom in far enough and a smooth curve looks like a straight line. All of calculus builds on that.*

## Why it matters

Training a model means nudging its parameters to make a loss smaller, and the nudges come from **slopes**. Slopes only exist where a function is smooth: no jumps, no corners. This lesson builds the intuition for that: what a function is, what it means to look at it "up close", and what goes wrong at holes, jumps and corners. It also explains something that puzzles many beginners: why classifiers are trained on log loss rather than on the accuracy we actually care about.

## Intuition

```
  zoom in on x² at x = 1                    zoom in on ReLU at 0

  window      ±1      ±0.1     ±0.01        window      ±1      ±0.1     ±0.01
  bend       0.66    0.066    0.0066        bend       0.25     0.25      0.25
             curved  nearly   straight                 a V      a V       a V

  limit of f at a = the value f(x) heads to as x closes in on a, from BOTH sides
  continuous at a = f(a) exists, the limit exists, and they're equal (no lifting the pen)
```

**A limit can exist where the function doesn't:** (x² − 1) / (x − 1) is 0 / 0 at x = 1, but its values head to 2 from both sides.

## Definitions

| Term | Definition |
|---|---|
| **function** | a rule that gives exactly one output for each allowed input |
| **domain** | the inputs a function accepts (log needs x > 0; 1/x needs x ≠ 0) |
| **composition** | feeding one function's output into another, as in sigmoid(w · x + b) |
| **limit** | the value f(x) approaches as x approaches a point a (or grows without end), the same from both sides |
| **one-sided limit** | the value approached from the left only or from the right only |
| **continuous** | no holes, jumps or blow-ups: f(a) exists and equals the limit at a |
| **smooth** | continuous, and straight when you zoom in, at every point (no corners) |
| **asymptote** | a value a function approaches but never reaches, like 1 for the sigmoid as x → ∞ |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| bend of x² near x = 1, windows ±1, ±0.1, ±0.01 | 0.66, 0.066, 0.0066 of the window: 10× zoom, 10× straighter; slope 2 |
| bend of ReLU near 0, any window | 0.25: the corner never straightens |
| (x² − 1) / (x − 1) as x → 1 | 2, although the function has no value at 1 |
| the step function at 0 | no limit: 0 from the left, 1 from the right |
| (eʰ − 1) / h on a computer | best at h ≈ 10⁻⁸ (error 6 × 10⁻⁹); exactly 0 at h = 10⁻¹⁶ |
| (1 + 1/n)ⁿ on a computer | 2.71828 at n = 10⁶, 3.035 at n = 10¹⁵, 1 at n = 10¹⁶ |
| when does eˣ overtake x¹⁰? | at x ≈ 35.8, and it's never caught |
| challenge: accuracy vs log loss of a petal-width threshold | accuracy is a staircase with 14 values; the smooth log loss is lowest at t = 1.638, which has the best accuracy (94%) |

<details>
<summary><strong>Optional deep dive: the precise definitions</strong></summary>

### The ε–δ definition of a limit

"lim (x → a) f(x) = L" means: for every tolerance ε > 0, however small, there's a distance δ > 0 such that every x within δ of a (other than a itself) gives an f(x) within ε of L. In words: you can make f(x) as close to L as you like by taking x close enough to a. The continuity checker in exercise 3 is a numerical version of this, with one fixed ε (`tol`) and one δ (`h`).

### Rules for limits

Limits of sums, products and quotients are the sums, products and quotients of the limits (as long as you don't divide by 0). That's why polynomials, eˣ, sin and the sigmoid are continuous everywhere, and why compositions of continuous functions are continuous: neural networks made of linear layers and continuous activations are continuous functions of their inputs and weights.

### Why corners are fine in practice

ReLU has no slope at exactly 0, but a network rarely lands exactly there, and libraries simply use 0 (or 1) as the slope at that point. Gradient descent copes with functions that are smooth everywhere except at a few points. Smooth stand-ins exist when needed: softplus, log(1 + eˣ), is a smooth ReLU.

### Floating point and limits

Section 6 of the lesson is a preview of numerical differentiation: the error of a difference quotient has a part that shrinks with h (truncation) and a part that grows as h shrinks (rounding, about 10⁻¹⁶ / h). The best h balances them, near √(10⁻¹⁶) = 10⁻⁸. Lesson 2 uses this.

</details>

## Summary

- A **function** maps each input to one output; NumPy evaluates it on whole arrays. Outside the **domain**, NumPy returns `nan` or `inf` instead of raising an error.
- **Smooth curves look straight when you zoom in**; the slope of that line is the derivative (next lesson). Corners like ReLU's never straighten.
- A **limit** is where the output heads near a point, from both sides. It can exist where the function has a hole, and fails at jumps, blow-ups and wild oscillation.
- **Continuous** means no holes, jumps or blow-ups; **smooth** also rules out corners.
- On a computer, estimate limits with h down to about 10⁻⁸, and prefer formulas without cancellation.
- **Machine learning trains on smooth losses** because a staircase like accuracy gives no slope to follow.

## Further reading

- 3Blue1Brown, [*Essence of calculus*](https://www.3blue1brown.com/topics/calculus), chapter 7: "Limits, L'Hôpital's rule, and epsilon delta definitions" (video).
- G. Strang, *Calculus*, 3rd ed. (2017), Wellesley-Cambridge Press; the earlier edition is free on [MIT OpenCourseWare](https://ocw.mit.edu/courses/res-18-001-calculus-online-textbook-spring-2005/), chapter 2.
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/), Cambridge University Press, chapter 5.
- Data: Fisher's iris measurements (Fisher, 1936; Anderson, 1935), bundled with Plotly.

## Navigation

← Previous module: [M02 Linear Algebra](../../02-linear-algebra/) · Next: [M03-02 Derivatives as slope and rate of change](../02-derivatives/) →
