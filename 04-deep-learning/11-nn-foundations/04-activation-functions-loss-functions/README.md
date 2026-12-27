# Activation Functions and Loss Functions

*M11 Neural Network Foundations · Part 4: Deep Learning · Lesson 4 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/04-activation-functions-loss-functions/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • compare sigmoid, tanh, ReLU, leaky ReLU and GELU by their **slopes**<br>• explain why the blame vanishes or explodes in deep networks<br>• choose the size of the starting weights (Xavier, He)<br>• choose the loss for your task, and compute it safely from raw scores |
| **Before you start** | [M11-03 Backpropagation](../03-backpropagation-step-by-step/), [M08-03 Logistic regression](../../../03-machine-learning/08-supervised/03-logistic-regression/) |
| **Time** | about 75 minutes for the lesson, 90 for the exercises |
| **Compute** | any computer, or Colab (no GPU needed) |
| **Data** | 10,000 pictures from [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT licence, 4 MB, downloaded once) |

## The picture

![Size of the blame at each of 20 hidden layers, on a logarithmic scale. With ReLU and gain root 2 and with tanh it stays nearly the same; with the sigmoid it falls to about a trillionth at layer 1; with too small weights it vanishes, with too large weights it grows a millionfold.](images/a-message-through-20-layers.png)

*The blame travels from right to left. Only with the right bend and the right starting size does it arrive.*

## Why it matters

A network with eight layers can reach 83% on pictures of clothes, or do nothing but guess. Same data, same size, same training. The difference is one function and one number: the bend, and the size of the starting weights. The loss matters just as much. It tells the network what counts as a bad mistake.

## Intuition

**Activation:** think of the game "telephone". On the way back, the blame is whispered from layer to layer. A sigmoid passes on at most a quarter of it. After 20 people, nothing is left. ReLU passes it on word for word, or not at all.

**Loss:** two teachers. One says "wrong" in the same quiet voice to everyone who is completely wrong. The other gets louder, the surer you are of a wrong answer. The second is cross-entropy.

## Definitions

| Activation | Formula | Largest slope | Used |
|---|---|---|---|
| sigmoid | $\sigma(z) = 1 / (1 + e^{-z})$ | 0.25 | last layer for yes or no; gates |
| tanh | $\tanh(z)$ | 1 | recurrent networks |
| ReLU | $\max(0, z)$ | 1 | the standard for hidden layers |
| leaky ReLU | $z$ for $z > 0$, else a small multiple of $z$ | 1 | when neurons die |
| GELU | $z \cdot \Phi(z)$ | about 1.13 | transformers |

| Task | Last layer | Loss |
|---|---|---|
| a number | nothing | $(\hat{y} - y)^2$; Huber or $\lvert \hat{y} - y \rvert$ with outliers |
| yes or no | sigmoid | $-y \ln p - (1 - y) \ln (1 - p)$ |
| one of K classes | softmax, $p_k = e^{z_k} / \sum_j e^{z_j}$ | $-\ln p_{\text{true}}$ |
| several labels at once | one sigmoid per label | yes-or-no loss for each |

**Starting weights:** variance $1/n$ for tanh (Xavier), $2/n$ for ReLU (He), where $n$ is the number of inputs.

## Results from the lesson

| Experiment | Result |
|---|---|
| blame at layer 1 of 20 | sigmoid: about a trillionth of what layer 20 gets; ReLU with a good start: about 80% |
| 8 hidden layers, 8 rounds | sigmoid: guessing; tanh, ReLU, GELU with a good start: 83 to 84% |
| the same ReLU network with weights 14 times smaller | guessing |
| cross-entropy against squared error, fresh start | no real difference |
| the same after training on wrong labels | after one round: 72% against 25% |

![Left: two losses against the score of the true class. Cross-entropy rises like a straight line for wrong answers, squared error becomes flat at 2. Right: the push towards the truth. For confident wrong answers, it is almost 1 for cross-entropy and almost 0 for squared error.](images/who-corrects-a-confident-mistake.png)

*Confident, but wrong: cross-entropy pushes with full force, squared error hardly at all.*

## The playground

| Section | What you do |
|---|---|
| Bends and slopes | slide along five functions (works without a kernel) |
| The message through 20 layers | find the best starting size (works without a kernel) |
| Two landscapes | rotate both losses in 3D (works without a kernel) |
| From scores to probabilities | turn the temperature of the softmax (works without a kernel) |
| The wild point | drag an outlier, compare three losses |
| Your own deep network | choose bend, depth and start, then train |
| **Train a deep network live** | press ▶, see the signals and the blame in every layer change |
| Quiz | seven questions |

## Exercises

1. A very leaky neuron.
2. Several labels at once: a loss that survives huge scores.
3. The Huber loss and its slope.
4. A loss made to measure: how many umbrellas?
5. The right gain for any bend.
6. Challenge: invent an activation function, and train 8 layers with it.

## Which loss?

```mermaid
flowchart TD
    Q{"What do you predict?"} -->|a number| N{"Wild outliers?"}
    N -->|no| MSE["mean squared error"]
    N -->|yes| H["Huber or MAE"]
    Q -->|a class| K{"How many can be right?"}
    K -->|exactly one| CE["cross-entropy<br>(softmax)"]
    K -->|several| B["binary cross-entropy<br>for each label (sigmoid)"]
```

<details>
<summary><b>Deep dive: where the 2 in He initialisation comes from</b></summary>

Let the weights be independent, with mean 0 and variance $v$. For a neuron with $n$ inputs $h_i$:

$$\text{Var}(z) = \sum_{i=1}^{n} \text{Var}(w_i h_i) = n \, v \, E[h^2].$$

(It's $E[h^2]$ and not $\text{Var}(h)$, since $E[(wh)^2] = E[w^2] E[h^2]$, and outputs of ReLU don't have the mean 0.)

The inputs $h = \max(0, z')$ come from sums $z'$ of the layer before, which are symmetric around 0. So exactly half of $E[z'^2]$ survives:

$$E[h^2] = \tfrac{1}{2} \text{Var}(z') \quad\Rightarrow\quad \text{Var}(z) = \frac{n v}{2} \, \text{Var}(z').$$

The variance stays the same from layer to layer if $v = 2/n$. After $L$ layers, a wrong choice is raised to the power $L$: with $v = 1/n$ and 20 layers, the variance shrinks by $2^{20}$, about a million.

On the way back, the same argument works with the number of **outputs** instead of inputs. For layers of equal width, one choice fits both.

</details>

## Summary

- On the way back, every layer multiplies the blame. It can vanish or explode.
- ReLU passes it on unchanged while it's on. Sigmoids shrink it at least by 4.
- Start with weights of variance 2/n for ReLU and 1/n for tanh.
- Mean squared error for numbers, cross-entropy for classes.
- Cross-entropy corrects confident mistakes with full force.
- Compute the loss from raw scores, never from finished probabilities.

## Further reading

- Xavier Glorot, Yoshua Bengio (2010), [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html).
- Kaiming He and others (2015), [Delving deep into rectifiers](https://arxiv.org/abs/1502.01852).
- Dan Hendrycks, Kevin Gimpel (2016), [Gaussian error linear units](https://arxiv.org/abs/1606.08415).
- Han Xiao, Kashif Rasul, Roland Vollgraf (2017), [Fashion-MNIST](https://arxiv.org/abs/1708.07747).

## Navigation

← Previous: [M11-03 Backpropagation step by step](../03-backpropagation-step-by-step/) · ↑ [M11 Neural Network Foundations](../) · Next: [M11-05 PyTorch basics](../05-pytorch-basics/) →
