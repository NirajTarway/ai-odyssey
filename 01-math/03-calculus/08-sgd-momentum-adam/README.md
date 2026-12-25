# Stochastic gradient descent, momentum, Adam

*M03 Calculus & Optimization · Part 1: Math · Lesson 8 of 9*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/08-sgd-momentum-adam/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/08-sgd-momentum-adam/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/08-sgd-momentum-adam/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/01-math/03-calculus/08-sgd-momentum-adam/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • compare **full-batch**, **mini-batch** and **stochastic** gradient descent, and measure the noise of a mini-batch gradient<br>• think in **epochs**, and see why mini-batches make far more progress per pass through the data<br>• get below the **noise floor** with a decaying learning rate<br>• speed through narrow valleys with **momentum**<br>• understand **adaptive learning rates** (RMSProp, Adam), and race four optimisers on the Rosenbrock valley |
| **Before you start** | [Lesson 7: Gradient descent](../07-gradient-descent/) |
| **Time** | about 155 minutes (lesson 60, playground 45, exercises 50) |
| **Compute** | any laptop or free Google Colab, no GPU. California Housing (about 400 KB) is downloaded once by scikit-learn; without internet a clearly labelled simulated stand-in is used |

## The picture

![Three paths in a long, narrow valley. Plain gradient descent zigzags and is still far away after 80 steps; the two momentum paths have reached the area of the minimum.](images/momentum.png)

*A heavy ball in a narrow valley: momentum cancels the zigzag. Plain gradient descent needs 456 steps here, momentum 81.*

## Why it matters

Lesson 7's gradient descent touches every training example at every step. With millions of examples that's far too slow, so every modern model, from logistic regression at scale to large language models, is trained on small random **mini-batches** instead. The noisy steps that result need care (a decaying learning rate), and real losses have narrow, curved valleys that plain descent crawls along. **Momentum** and **adaptive** methods like **Adam** fix both, and Adam is the default optimiser for neural networks. This lesson builds all of them from a few lines of NumPy.

## Intuition

```
  full batch:  average all n gradients, one careful step     ->  few, slow, exact steps per epoch
  mini-batch:  average b random gradients (b = 32 ... 512)   ->  many cheap steps; error ~ 1/sqrt(b)

  momentum:    v <- beta v + g,  theta <- theta - eta v
               zig-zags across a valley cancel, steps along the floor add up (a heavy ball)

  Adam:        v = average of g,  s = average of g^2,  step = eta v / sqrt(s)
               every weight moves about eta per step, whatever the size of its gradient
```

**Cheap noisy steps beat expensive exact ones**, as long as you shuffle, decay the rate, and give the optimiser some memory.

## Definitions

| Term | Definition |
|---|---|
| **mini-batch** | a random subset of the training rows used to estimate the gradient for one step |
| **stochastic gradient descent (SGD)** | gradient descent with mini-batch gradients (strictly, batch size 1; in practice any small batch) |
| **epoch** | one pass through the whole training set (n / b steps with batch size b) |
| **noise floor** | the level at which a constant-rate SGD loss stops improving and jiggles around the minimum |
| **learning-rate schedule** | a rate that changes during training, for example η / (1 + k / 500) at step k |
| **momentum** | a running sum of past gradients (velocity) that sets the step: v ← βv + g, θ ← θ − ηv |
| **RMSProp** | divides each weight's step by the root of a running average of its squared gradients |
| **Adam** | momentum + RMSProp + bias correction for the first steps; defaults η = 0.001, β₁ = 0.9, β₂ = 0.999 |

### Results you'll meet in the lesson

| Question | Answer |
|---|---|
| error of a mini-batch gradient, batch 1 → 1,024 | 11.9 → 0.41 (full gradient length 4.56): it halves for every 4 times more rows |
| loss after one epoch (least squares 0.4324) | full batch 0.831; batches of 256: 0.447; batches of 32: 0.444 |
| batches of 32, last-epoch average excess loss | constant rate 0.1: 0.017; constant 0.01: 0.0015; decaying 0.1 / (1 + k / 500): 0.0020 |
| narrow valley (condition number 100), steps to within 0.001 | gradient descent 456; momentum 130 (β 0.9) or 81 (β 0.8); Adam 120 |
| Rosenbrock from (−1.5, 2), steps to within 0.01 of (1, 1) | gradient descent 11,942; momentum 3,925; RMSProp 4,871; Adam 1,592 |
| exercises: SGD on data sorted by house value | loss 1.90 after 5 epochs vs 0.434 shuffled |
| challenge: tuned on Rosenbrock | momentum fastest (558 steps), Adam close (592) and the most forgiving (15 of 21 rates arrive, none diverge) |

<details>
<summary><strong>Optional deep dive: why mini-batches work, and what the momentum and Adam updates really do</strong></summary>

### Unbiased but noisy

The loss is an average over rows, L(θ) = (1/n) Σ ℓᵢ(θ), so its gradient is the average of the per-row gradients. A batch B drawn at random gives (1/b) Σ_{i∈B} ∇ℓᵢ, whose **expected value is the full gradient** and whose variance falls like σ²/b. SGD therefore follows the true gradient on average; with a constant rate it hovers in a region around the minimum whose size grows with η and σ²/b. Shrinking η over time (with Σ ηₖ = ∞ but Σ ηₖ² < ∞, the Robbins-Monro conditions, 1951) makes it converge.

### Momentum as a filter

Unrolling v ← βv + g gives vₖ = gₖ + β gₖ₋₁ + β² gₖ₋₂ + ...: a sum of past gradients with geometrically decaying weights, about 1/(1 − β) of them (10 for β = 0.9). Components that keep their sign (along a valley floor) add up to about g/(1 − β); components that flip sign (across the valley) nearly cancel. On a quadratic with condition number κ, well-tuned momentum ("heavy ball", Polyak 1964) needs about √κ times more steps than a round bowl, versus κ times for plain descent.

### Adam's step size

Adam's step is η v̂ / √ŝ, a ratio of the average gradient to the root of the average squared gradient. If the gradient is steady, the ratio is ±1 and the step is η; if it's mostly noise (or flips sign), v̂ is small next to √ŝ and the step shrinks. So η is roughly the largest distance a weight can move in one step, which is why Adam is robust to the scale of the gradients and why its learning rate means something different from SGD's. AdamW (Loshchilov and Hutter, 2019) adds weight decay separately from this rescaling, and trains most large language models.

</details>

## Summary

- **Mini-batch SGD** estimates the gradient from b random rows: unbiased, with error ∝ 1/√b. Per epoch it makes far more progress than full-batch descent.
- **Shuffle every epoch**: sorted batches are biased, and SGD chases them.
- With a constant rate SGD stalls at a **noise floor**; a **decaying schedule** gets both fast early progress and a calm finish.
- **Momentum** cancels zig-zags and accelerates along valley floors; **RMSProp** and **Adam** scale each weight's step by its recent gradients.
- **Adam is the robust default**; tuned SGD with momentum can match it. On a round bowl with a good rate, momentum only adds overshoot.

## Further reading

- G. Goh (2017), ["Why momentum really works"](https://distill.pub/2017/momentum/), *Distill* (interactive essay).
- S. Ruder (2016), ["An overview of gradient descent optimization algorithms"](https://arxiv.org/abs/1609.04747), arXiv:1609.04747 (SGD, momentum, Nesterov, Adagrad, RMSProp, Adam side by side).
- D. P. Kingma and J. Ba (2015), ["Adam: A method for stochastic optimization"](https://arxiv.org/abs/1412.6980), *ICLR*.
- I. Goodfellow, Y. Bengio and A. Courville (2016), [*Deep Learning*](https://www.deeplearningbook.org/), MIT Press, chapter 8 (optimisation for training deep models).
- Data: California Housing (Pace and Barry, 1997, "Sparse spatial autoregressions", *Statistics & Probability Letters*), via scikit-learn.

## Navigation

← Previous: [M03-07 Gradient descent](../07-gradient-descent/) · Next: [M03-09 Jacobian, Hessian and Taylor approximations](../09-jacobian-hessian-taylor/) (optional) →
