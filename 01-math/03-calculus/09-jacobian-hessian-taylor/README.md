# Jacobian, Hessian and Taylor approximations (optional)

*M03 Calculus & Optimization · Part 1: Math · Lesson 9 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/09-jacobian-hessian-taylor/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/09-jacobian-hessian-taylor/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/09-jacobian-hessian-taylor/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/09-jacobian-hessian-taylor/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • approximate a function near a point with **Taylor polynomials**, and know how fast their error shrinks and where they stop working<br>• build the **Jacobian** of a vector function and read it as a local linear map (and see backpropagation as a product of Jacobians)<br>• build the **Hessian** of a loss and read its eigenvalues as curvatures<br>• minimise the **quadratic model** of a loss with **Newton's method**, and know its strengths and traps<br>• explain why deep learning uses first-order methods, and what quasi-Newton methods do |
| **Before you start** | [Lesson 4: Partial derivatives and gradients](../04-partial-derivatives-gradients/) and [Lesson 7: Gradient descent](../07-gradient-descent/) |
| **Time** | about 150 minutes (lesson 55, playground 45, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU and no downloads (example functions plus the tips and iris data bundled with Plotly) |

This lesson is **optional**: nothing later depends on it, but it explains *why* the optimisers of Lessons 7 and 8 behave as they do.

## The picture

![The curve eˣ with its best straight line and its best parabola at x = 0. The parabola follows it for longer.](images/line-then-parabola.png)

*A derivative gives the best straight line. The second derivative adds the bend, and the approximation holds for longer.*

## Why it matters

Every optimiser works with a simplified model of the loss near the current weights. Gradient descent uses the tangent (a first-order Taylor approximation) and needs a step size; Newton's method uses the best-fitting bowl (second order) and needs none, which makes it dramatically faster when it applies: logistic regression in 7 steps instead of 1,000. The Hessian's eigenvalues explain learning-rate limits and slow valleys, and the Jacobian is what backpropagation multiplies through a network. Knowing why Newton's method is too expensive for neural networks explains the shape of modern deep-learning optimisers.

## Intuition

```
  order 0:  f(a)                                  a level line
  order 1:  f(a) + f'(a) h                        the tangent       -> gradient descent
  order 2:  ... + f''(a) h^2 / 2                  the best parabola -> Newton's method: jump to its bottom
  order N:  ... + f^(N)(a) h^N / N!               hugs f further out (up to a radius)

  many inputs:  f(a + d) ~ f(a) + J d             J = Jacobian (first derivatives, a matrix)
  scalar loss:  L(t + d) ~ L + g.d + d.H d / 2    H = Hessian (second derivatives); Newton: d = -H^-1 g
```

**Every optimiser trusts a local model of the loss**; the better the model, the bigger the step it can take, and the more it costs.

## Definitions

| Term | Definition |
|---|---|
| **Taylor polynomial** | the polynomial of order N matching f and its first N derivatives at a point a |
| **radius of convergence** | how far from a the Taylor series still converges to f (1 for log(1 + x) and 1/(1 + x²) at 0) |
| **Jacobian** | the matrix of first partial derivatives of a vector function: row i, column j holds ∂fᵢ/∂xⱼ |
| **Hessian** | the symmetric matrix of second partial derivatives of a scalar function; its eigenvalues are the principal curvatures |
| **quadratic model** | L(θ + d) ≈ L(θ) + gᵀd + ½ dᵀHd, the second-order Taylor approximation of a loss |
| **Newton's method** | repeat θ ← θ − H⁻¹g: jump to the critical point of the quadratic model |
| **quadratic convergence** | the error is roughly squared at each step, doubling the number of correct digits |
| **quasi-Newton (BFGS, L-BFGS)** | methods that build an approximation of H⁻¹ from successive gradients, without computing H |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| eˣ near 0: line vs parabola at h = 0.1 | errors 0.0052 and 0.00017 (shrinking like h² and h³) |
| log(1 + x) at x = 1.5, Taylor order 1 → 20 | the error grows, to 98: outside the radius of convergence |
| Jacobian of polar coordinates at r = 2 | determinant 2 = r, the area scale of r dr dθ |
| softmax Jacobian at z = (2, 1, 0.1) | diag(p) − ppᵀ, columns summing to 0 |
| Hessian of the tip-line loss | [[940.8, 39.6], [39.6, 2]], eigenvalues 0.335 and 942.5 |
| Newton's method | 1 step on the tip line; 7 on logistic regression (gradient 7 × 10⁻¹⁰); 6-7 on Rosenbrock, via a jump to f = 1,412 |
| Newton on x⁴ − 4x² + x from 0.5 | converges to the local **maximum** at 0.126 |
| BFGS on Rosenbrock | 32-37 iterations, no Hessian |
| challenge: 200 random starts on Rosenbrock | pure Newton median 5 steps but 191 runs go uphill; damped Newton 13; BFGS 26 |

<details>
<summary><strong>Optional deep dive: Taylor's remainder, Newton's quadratic convergence, and BFGS</strong></summary>

### How big is the error?

Taylor's theorem with the Lagrange remainder says f(a + h) = T_N(h) + f⁽ᴺ⁺¹⁾(ξ) h^(N+1) / (N + 1)! for some ξ between a and a + h. So if the (N + 1)th derivative is bounded near a, the error shrinks like h^(N+1). For eˣ and sin x, the factorial in the denominator eventually beats any power of h, so the series converges everywhere. For log(1 + x), the derivatives grow like N!/(1 + x)^(N+1), and the series only converges for |x| < 1.

### Why Newton converges quadratically

Near a minimum θ* with a positive definite Hessian, write the error e = θ − θ*. A Newton step solves the quadratic model exactly, so the only error left comes from the third-order terms the model ignored: ‖e_new‖ ≤ C ‖e‖² for some constant C. Once ‖e‖ < 1/C, each step squares the error: 10⁻², 10⁻⁴, 10⁻⁸, 10⁻¹⁶. Far from θ*, there's no such guarantee, which is why practical versions add a line search or a trust region.

### BFGS in one paragraph

After a step s = θ_new − θ, the change in gradient y = g_new − g satisfies y ≈ H s (the Hessian is the Jacobian of the gradient). BFGS keeps a matrix B ≈ H⁻¹ and updates it after each step with the smallest symmetric, positive definite correction that makes B y = s exactly. It needs only gradients, keeps B positive definite (so every step goes downhill), and converges superlinearly near the minimum. L-BFGS stores only the last few (s, y) pairs instead of B, so its memory is O(d): that's what scikit-learn uses for logistic regression.

</details>

## Summary

- **Taylor polynomials** approximate f near a: order 1 (tangent) errs like h², order 2 like h³. Higher orders reach further, but only within the **radius of convergence**.
- The **Jacobian** is the matrix of first derivatives of a vector function: the local linear map; det J is the local area scale. The chain rule multiplies Jacobians, which is backpropagation.
- The **Hessian** is the matrix of second derivatives of a loss: its eigenvalues are the curvatures behind learning-rate limits and slow valleys.
- **Newton's method** jumps to the bottom of the quadratic model: one step on a quadratic, quadratic convergence near a minimum. But it costs d² memory and d³ work per step, and without safeguards it can go uphill or converge to maxima and saddles.
- **BFGS / L-BFGS** approximate the curvature from gradients (standard for small and medium models); **SGD-type methods** win for deep networks.

## Further reading

- 3Blue1Brown, [*Essence of calculus*](https://www.3blue1brown.com/topics/calculus), chapter 11: "Taylor series" (video).
- J. Nocedal and S. J. Wright (2006), *Numerical Optimization*, 2nd edition, Springer, chapters 2-3 (Taylor models, Newton's method, line searches) and 6 (BFGS).
- M. P. Deisenroth, A. A. Faisal and C. S. Ong (2020), [*Mathematics for Machine Learning*](https://mml-book.github.io/), Cambridge University Press, sections 5.3-5.8 (Jacobians, Hessians, Taylor series).
- I. Goodfellow, Y. Bengio and A. Courville (2016), [*Deep Learning*](https://www.deeplearningbook.org/), MIT Press, section 8.6 (approximate second-order methods).
- Data: restaurant tips (Bryant and Smith, 1995) and iris (Fisher, 1936), both bundled with Plotly.

## Navigation

← Previous: [M03-08 Stochastic gradient descent, momentum and Adam](../08-sgd-momentum-adam/) · Up: [M03 Calculus & Optimization](../) · Next: [Part 1 capstone](../../capstone/) →
