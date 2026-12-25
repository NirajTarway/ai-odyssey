# Derivatives as slope and rate of change

*M03 Calculus & Optimization · Part 1: Math · Lesson 2 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/02-derivatives/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/02-derivatives/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/02-derivatives/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/02-derivatives/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • measure an average **rate of change** from real data (population growth)<br>• define the **derivative** as the limit of secant slopes: the slope of the tangent<br>• compute derivatives **numerically**, with the centred difference and a sensible step h<br>• read the derivative as a **function**: rising, falling, peaks and valleys<br>• use the slope of a loss to decide **which way to move a weight** |
| **Before you start** | [Lesson 1: Functions, limits, continuity](../01-functions-limits-continuity/) |
| **Time** | about 150 minutes (lesson 50, playground 45, exercises 55) |
| **Compute** | any laptop or free Google Colab, no GPU and no downloads (Plotly's bundled Gapminder and tips data; a simulated GPS track in exercise 4) |

## The picture

![The curve y = x² with secant lines through (1, 1) for steps of 2, 1, 0.5 and 0.1. Their slopes, 4, 3, 2.5 and 2.1, approach the tangent's slope, 2.](images/secants-to-tangent.png)

*How steep is a curve at one point? Join it to a second point, then slide that point closer.*

## Why it matters

Every model in this course learns by following slopes. The derivative answers one question: if I nudge this input a little, how much does the output change, and in which direction? For a population it's the growth rate; for a moving car, its speed; for a model's loss, the direction that makes the model better. This lesson builds the idea from data and pictures, and gives you a numerical derivative you can apply to any function, including ones with no formula at all.

## Intuition

```
  secant slope  (f(a + h) - f(a)) / h                f(x) = x², a = 1
                                                      h = 1      slope 3
  as h -> 0 the secant turns into the tangent         h = 0.1    slope 2.1
                                                      h = 0.001  slope 2.001   ->  f'(1) = 2

  numerically:  f'(x) ≈ (f(x + h) - f(x - h)) / (2h)   with h ≈ 1e-5

  f' > 0  rising      f' < 0  falling      f' = 0  peak, valley or pause
```

**The loss slope is a compass:** for the rule tip = w × bill, the slope of the error is −41 at w = 0.10 (go right) and +53 at w = 0.20 (go left); it's 0 at the best w, 0.1437.

## Definitions

| Term | Definition |
|---|---|
| **average rate of change** | (f(b) − f(a)) / (b − a): the change in output per unit of input over a step |
| **secant** | the line through two points of a curve; its slope is the average rate of change |
| **tangent** | the line that just touches a curve at a point: the limit of secants |
| **derivative** f′(a) | lim (h → 0) of (f(a + h) − f(a)) / h: the slope of the tangent, the instantaneous rate of change |
| **forward / centred difference** | (f(x + h) − f(x)) / h and (f(x + h) − f(x − h)) / (2h): numerical estimates of f′(x), with errors ∝ h and ∝ h² |
| **differentiable** | has a derivative: smooth there, no corner or break |
| **second derivative** f″ | the derivative of the derivative: curvature (exercise 3) |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| India's population growth, 1952–57 vs 1992–97 vs 2002–07 | 7.4, 17.4 and 15.2 million people per year: the rate peaked in the 1990s |
| secant slopes of x² at 1, h = 1, 0.1, 0.01 | 3, 2.1, 2.01: the derivative is 2 (in general 2a) |
| best h for the slope of eˣ at 1 | forward: 10⁻⁸ (error 7 × 10⁻⁹); centred: 10⁻⁵ to 10⁻⁷ (error about 10⁻¹⁰) |
| slope of the sigmoid at 0 | 0.25 = s(1 − s) |
| slope of ReLU at 0 | none: 0 from the left, 1 from the right (the centred difference wrongly says 0.5) |
| relative population growth in 2002–07 | Nigeria 2.4%, India 1.4%, China 0.6%, Japan 0.06% per year |
| slope of the tip-rule loss at w = 0.10, 0.15, 0.20 | −41, +5.9, +53: the valley is at w = 0.1437 |

<details>
<summary><strong>Optional deep dive: why the centred difference wins, and what libraries do</strong></summary>

### Taylor's view of the error

Near x, a smooth function is f(x + h) = f(x) + h f′(x) + h² f″(x) / 2 + h³ f‴(x) / 6 + ... (Lesson 9). So the forward difference is f′(x) + h f″(x) / 2 + ...: its error is proportional to h. In the centred difference the h² terms of f(x + h) and f(x − h) cancel, leaving f′(x) + h² f‴(x) / 6 + ...: error proportional to h².

### The best step

Rounding adds an error of about ε / h, with ε ≈ 10⁻¹⁶. Balancing it against the truncation error gives h ≈ √ε ≈ 10⁻⁸ for the forward difference and h ≈ ε^(1/3) ≈ 10⁻⁵ for the centred one, exactly what the error plots show.

### Automatic differentiation

Deep-learning libraries (PyTorch, JAX, TensorFlow) don't use finite differences: they apply the differentiation rules of the next lesson automatically, step by step through the code, giving exact slopes to full precision at the cost of about one extra evaluation. Numerical differences are still used to **check** those gradients ("gradient checking"), exactly as section 5 of the lesson checks the known formulas.

### Noisy data

Differencing noisy measurements amplifies the noise (exercise 4). Standard remedies fit a smooth curve first: polynomial fits, splines, or the Savitzky–Golay filter (`scipy.signal.savgol_filter` with `deriv=1`).

</details>

## Summary

- The **average rate of change** over a step is the slope of a secant; with data, that's the best you can do.
- The **derivative** is the limit of secant slopes as the step shrinks: the slope of the tangent and the instantaneous rate of change, in units of output per input.
- **Numerically**, use the centred difference with h ≈ 10⁻⁵; at corners no recipe can find a derivative that doesn't exist.
- **f′ is a function**: positive where f rises, negative where it falls, zero at peaks and valleys. Known results: (xⁿ)′ = n xⁿ⁻¹, (eˣ)′ = eˣ, (log x)′ = 1/x, (sin x)′ = cos x, sigmoid′ = s(1 − s).
- **In ML**, the slope of the loss tells each weight which way to move: the core of gradient descent.

## Further reading

- 3Blue1Brown, [*Essence of calculus*](https://www.3blue1brown.com/topics/calculus), chapters 2 and 3: "The paradox of the derivative" and "Derivative formulas through geometry" (videos).
- G. Strang, *Calculus*, 3rd ed. (2017), Wellesley-Cambridge Press; the earlier edition is free on [MIT OpenCourseWare](https://ocw.mit.edu/courses/res-18-001-calculus-online-textbook-spring-2005/), chapters 1 and 2.
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/), Cambridge University Press, section 5.1.
- Data: Gapminder population figures (gapminder.org, via Plotly's bundled excerpt); restaurant tips (Bryant and Smith, 1995, bundled with Plotly).

## Navigation

← Previous: [M03-01 Functions, limits, continuity](../01-functions-limits-continuity/) · Next: [M03-03 Differentiation rules and the chain rule](../03-differentiation-rules-chain-rule/) →
