# Partial derivatives and gradients

*M03 Calculus & Optimization · Part 1: Math · Lesson 4 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/04-partial-derivatives-gradients/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/04-partial-derivatives-gradients/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/04-partial-derivatives-gradients/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/04-partial-derivatives-gradients/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • picture a function of two inputs as a **surface** and as a **contour map**<br>• find **partial derivatives** by slicing the surface, by hand and numerically<br>• combine them into the **gradient**, the arrow that points straight uphill, at right angles to the contours<br>• compute the slope in **any direction** with a dot product, ∇f · u<br>• compute the gradient of a real **loss surface** (predicting restaurant tips) and see why **feature scaling** changes where the gradient points |
| **Before you start** | [Lesson 3: Differentiation rules and the chain rule](../03-differentiation-rules-chain-rule/) and the dot product from [M02-02](../../02-linear-algebra/02-dot-product-norms-angles/) |
| **Time** | about 150 minutes (lesson 55, playground 45, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU and no downloads (the tips data is bundled with Plotly) |

## The picture

![Contour map of a bowl-shaped function with red arrows pointing outwards across the contours, longer where it is steeper, and the lowest point at the centre.](images/gradient-arrows.png)

*At every point the gradient is an arrow pointing straight uphill. To reach the lowest point, walk the other way.*

## Why it matters

A model's loss depends on many weights at once: two for a straight line, billions for a large language model. To improve the model, you need to know how the loss changes when each weight moves, and which combined move lowers it fastest. The **gradient** answers both: it lists one slope per weight, and as an arrow it points in the direction of steepest increase, so its negative is the steepest way down. Every training algorithm in this course, from gradient descent (Lesson 7) and Adam (Lesson 8) to backpropagation in neural networks (M11), is built on it.

## Intuition

```
  a surface f(x, y), seen from above as a contour map

       contours (equal height)          the gradient at a point
          .-------------.                  - one slope per input:  (df/dx, df/dy)
        .'   .-------.   '.                - points straight uphill
       |   .'   .-.   '.   |               - crosses the contours at right angles
       |  |    ( * )--->|  |  -> uphill    - is long where contours are tight
       |   '.   '-'   .'   |
        '.   '-------'   .'            slope in any unit direction u:   grad f · u
          '-------------'              (largest along the gradient, 0 along a contour)
```

**A partial derivative is an ordinary slope on one slice:** freeze every input but one, and differentiate as in Lessons 2 and 3.

## Definitions

| Term | Definition |
|---|---|
| **function of several variables** | a rule f(x, y, ...) that turns several inputs into one number; a surface when there are two inputs |
| **contour (level curve)** | the set of points where f has the same value; a contour map shows them like a hiking map |
| **partial derivative** ∂f/∂x | the slope of f when only x changes and every other input is held fixed |
| **gradient** ∇f | the vector of all partial derivatives, (∂f/∂x, ∂f/∂y, ...) |
| **directional derivative** | the slope in a unit direction u: ∇f · u = \|∇f\| cos θ |
| **steepest ascent / descent** | the gradient's direction / its opposite; the steepest slope is \|∇f\| |
| **loss surface** | a model's loss as a function of its weights |
| **condition number** | how many times more sharply a valley curves in its steepest direction than in its flattest; 1 means a round bowl |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| gradient of x² + 3y² at (1, 1) | (2x, 6y) = (2, 6); the numerical version agrees to about 10⁻¹⁰ |
| steepest slope at (1, 1) | \|∇f\| = 6.32, at 72° (the gradient's direction is 71.6°); zero at 162° and 342°, along the contour |
| tip-loss gradient at (w, b) = (0, 0) | (−135.2, −6.0): w's slope is 23 times b's because bills are large numbers |
| lowest tip loss | at w = 0.105 per dollar, b = $0.92, where the gradient is (0, 0) |
| raw vs standardised bill | the raw valley is 2,814 times steeper one way than the other; standardised, it's a round bowl, and downhill points straight at the minimum |
| exercise: f = x²y + 3y³ − 2x at (1, 2) | ∇f = (2, 37) |
| exercise: 3-weight tip model [1, bill, size] | least squares gives (0.669, 0.0927, 0.193), where the gradient −(2/n)Xᵀ(y − Xθ) is 0 |
| challenge: angle between downhill and the minimum | 81° raw, 68° centred, 0° standardised; condition numbers 2,814 / 79 / 1 |

<details>
<summary><strong>Optional deep dive: why the gradient is the steepest direction, and gradients of vectors</strong></summary>

### The steepest direction, in one line

For a tiny step of length ε in the unit direction u, f changes by about ε (∇f · u) = ε \|∇f\| cos θ, where θ is the angle between u and ∇f. cos θ is largest (1) at θ = 0, so the steepest climb is along the gradient, with slope \|∇f\|; it's −\|∇f\| straight against it, and 0 at right angles: along a contour, where f doesn't change. That's also why the gradient is perpendicular to the contours.

### Gradients in matrix form

For a linear model ŷ = Xθ with loss L = mean((y − Xθ)²), the chain rule gives ∇L = −(2/n) Xᵀ(y − Xθ): every weight's slope in one matrix product (Exercise 3). Setting it to zero gives the **normal equations** XᵀX θ = Xᵀy, which least squares solves directly.

### Why scaling matters

The curvature of that loss is (2/n) XᵀX, the same everywhere. When one input is measured in large units, that matrix has one huge and one tiny eigenvalue, the valley is long and thin, and the gradient points mostly across it. Standardising the inputs makes the curvature equal in every direction. Lessons 7 and 8 show the effect on gradient descent; Lesson 9 names that matrix: the Hessian.

### Several outputs: the Jacobian

When a function has several outputs (a layer of a neural network), each output has its own gradient. Stacked as rows, they form the **Jacobian** matrix (Lesson 9). Backpropagation multiplies Jacobians along the network: the chain rule of Lesson 3 in matrix form.

</details>

## Summary

- **Partial derivative:** freeze the other inputs and take an ordinary slope. Numerically: one centred difference per input.
- **Gradient** ∇f = all the partial derivatives. It points **straight uphill**, at **right angles to the contours**, and its length is the steepest slope.
- **Slope in direction u** = ∇f · u. Zero along a contour; most negative straight against the gradient: **−∇f is the steepest way down**.
- **At a minimum** (or maximum, or saddle) the gradient is **zero**.
- For a loss, the gradient tells every weight which way to move. **Scaling the inputs** changes the shape of the valley, and so where the gradient points: standardise before optimising.

## Further reading

- Khan Academy, [*Multivariable calculus*](https://www.khanacademy.org/math/multivariable-calculus), unit "Derivatives of multivariable functions": partial derivatives, the gradient and directional derivatives (videos by Grant Sanderson, and articles).
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/), Cambridge University Press, sections 5.2–5.3 (partial differentiation and gradients).
- Data: restaurant tips (Bryant and Smith, 1995), bundled with Plotly.

## Navigation

← Previous: [M03-03 Differentiation rules and the chain rule](../03-differentiation-rules-chain-rule/) · Next: [M03-05 Integrals as area](../05-integrals-area/) →
