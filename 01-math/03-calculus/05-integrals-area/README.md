# Integrals as area

*M03 Calculus & Optimization · Part 1: Math · Lesson 5 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/05-integrals-area/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/05-integrals-area/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/05-integrals-area/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/05-integrals-area/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read an integral as **adding up** thin pieces: distance from speed, area under a curve<br>• approximate areas with **Riemann sums** and watch them converge<br>• use the **fundamental theorem of calculus**: the slope of the accumulated area is the function<br>• compute **probabilities as areas** under a density, and build the **CDF** as an integral<br>• choose a **numerical integration** method (midpoint, trapezoid, Simpson, `scipy.integrate.quad`) |
| **Before you start** | [Lesson 2: Derivatives](../02-derivatives/) and the normal distribution from [M01-14](../../01-statistics/14-continuous-distributions/) |
| **Time** | about 150 minutes (lesson 55, playground 45, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU and no downloads (the iris data is bundled with Plotly) |

## The picture

![The area under x² from 0 to 2 approximated by four rectangles: 1.750 with left edges, 2.625 with midpoints, 3.750 with right edges. The true area is 2.667.](images/rectangles-under-a-curve.png)

*An area under a curve, from four rectangles. Where you measure the height matters: the middle is already close.*

## Why it matters

Derivatives turn totals into rates; integrals turn rates back into totals. In data science the most important totals are **probabilities**: for a continuous quantity, a probability is the area under its density, and the CDF, p-values and confidence levels are all areas. Expected values, normalising constants, information measures like cross-entropy, and the AUC used to compare classifiers are integrals too. Most of these areas have no formula, so knowing how numerical integration works, and how accurate it is, matters in practice.

## Intuition

```
  area under f from a to b  ~  sum of thin rectangles:  f(x1)·w + f(x2)·w + ... + f(xn)·w
                                                           -> exact as the width w -> 0

     |      ___
     |   __|   |__           probability:   P(a < X < b) = area under the density from a to b
     |  |  |   |  |__        CDF:           F(x) = area to the left of x
     |__|__|___|__|__|___    and back:      the slope of F is the density (fundamental theorem)
        a             b
```

**A density is not a probability; areas under it are.** The total area is 1, and a single exact value has probability 0.

## Definitions

| Term | Definition |
|---|---|
| **Riemann sum** | Σ f(xᵢ) × width over n equal slices, with xᵢ at the left edge, right edge or middle of each slice |
| **definite integral** ∫ₐᵇ f(x) dx | the limit of the Riemann sums as the slices get infinitely thin: the **signed** area between f and the x-axis |
| **antiderivative** F | a function whose derivative is f |
| **fundamental theorem of calculus** | the accumulated area A(x) = ∫ₐˣ f has slope f(x); so ∫ₐᵇ f = F(b) − F(a) for any antiderivative F |
| **probability density (PDF)** | a curve f ≥ 0 with total area 1, where P(a < X < b) = ∫ₐᵇ f(x) dx |
| **CDF** | F(x) = P(X ≤ x), the area under the density to the left of x |
| **expected value** | E[X] = ∫ x f(x) dx, the balance point of the density |
| **trapezoid / Simpson's rule** | numerical integration with straight lines (error ∝ 1/n²) or parabolas (error ∝ 1/n⁴) on each slice |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| ∫₀² x² dx with 4 rectangles | left 1.75, middle 2.625, right 3.75; exact 8/3 = 2.667 |
| ∫ sin x over [0, 2π] | 0 (signed area); the area of \|sin x\| is 4 |
| P(−1 < Z < 1) for a standard normal | 0.6827 (10 middle rectangles: 0.6835) |
| total area under e^(−x²/2) | √(2π) = 2.5066, which is why the normal density divides by it |
| F(1.645) | 0.95, built by adding strips to within 2 × 10⁻⁶ |
| iris setosa sepals between 4.75 and 5.25 cm | normal model 0.522, data 0.560 |
| ∫₀¹ eˣ dx with 10 slices: errors | left −8.4 × 10⁻², midpoint −7.2 × 10⁻⁴, trapezoid +1.4 × 10⁻³, Simpson +9.5 × 10⁻⁷ |
| exercise: bus waiting time, exponential with mean 2 | variance 4; P(wait > 5) = e^(−2.5) = 0.082 |
| challenge: AUC of petal width (virginica vs versicolor) | 0.9804 = P(virginica scores higher) + ½ P(tie) |

<details>
<summary><strong>Optional deep dive: why the rules converge at different speeds, and integrals in many dimensions</strong></summary>

### Error rates

Over one slice of width h, a flat-topped rectangle at the left edge misses the slope: an error of about ½ f′ h² per slice, so about ½ f′ (b − a) h overall, proportional to 1/n. At the midpoint, the slope's errors on the two halves cancel, leaving the curvature term, about −f″ h³ / 24 per slice: 1/n² overall. The trapezoid's error is +f″ h³ / 12 per slice, twice as large with the opposite sign, so the weighted mix (2 × midpoint + trapezoid) / 3 cancels it too: that's Simpson's rule, with error ∝ 1/n⁴. All of this assumes f is smooth; for √x near 0 (playground section 7) every rule slows down.

### Adaptive integration

`scipy.integrate.quad` uses Gauss–Kronrod rules from the QUADPACK library: a few cleverly placed points per interval, comparing two rules to estimate the error, and splitting the intervals where the estimate is too large. It also handles infinite limits by a change of variables.

### Many dimensions and Monte Carlo

A double integral is a volume (playground section 6); an integral over d variables needs a grid of nᵈ points, which is hopeless for d = 100. Instead, **Monte Carlo** integration (M01-17) averages f at random points: its error shrinks like 1/√n whatever the dimension. Training a model on samples is the same idea: the average loss over the data estimates the expected loss, an integral over all possible data.

</details>

## Summary

- An **integral** adds up infinitely many thin pieces: the **area under a curve**, the total from a rate.
- **Riemann sums** converge to it; middle rectangles converge far faster than left or right ones.
- Area is **signed**: parts below the axis count negative.
- **Fundamental theorem:** the slope of the accumulated area is the function, and ∫ₐᵇ f = F(b) − F(a).
- **Probability = area under a density**: P(a < X < b) = F(b) − F(a), with the CDF F as the accumulated area. The total area is 1.
- Numerically: midpoint and trapezoid (error ∝ 1/n²), Simpson (1/n⁴), `integrate.quad` for functions, `trapezoid` / `simpson` for data on a grid.

## Further reading

- 3Blue1Brown, [*Essence of calculus*](https://www.3blue1brown.com/topics/calculus), chapters 8 and 9: "Integration and the fundamental theorem of calculus" and "What does area have to do with slope?" (videos).
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/), Cambridge University Press, section 6.2 (probability densities and cumulative distribution functions).
- SciPy documentation, [*Integration (scipy.integrate)*](https://docs.scipy.org/doc/scipy/tutorial/integrate.html).
- Data: Fisher's iris measurements (Fisher, 1936; Anderson, 1935), bundled with Plotly.

## Navigation

← Previous: [M03-04 Partial derivatives and gradients](../04-partial-derivatives-gradients/) · Next: [M03-06 Minima, maxima and convexity](../06-minima-maxima-convexity/) →
