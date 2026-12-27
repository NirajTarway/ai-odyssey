# PyTorch Basics

*M11 Neural Network Foundations · Part 4: Deep Learning · Lesson 5 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/05-pytorch-basics/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/05-pytorch-basics/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/05-pytorch-basics/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/05-pytorch-basics/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • work with tensors, and move them to a graphics card<br>• let autograd compute slopes, checked against your own backpropagation<br>• write an `nn.Module`, a `Dataset` and a training loop<br>• read the most common error messages, and avoid the bugs without a message |
| **Before you start** | [M11-03 Backpropagation](../03-backpropagation-step-by-step/), [M11-04 Activation and loss functions](../04-activation-functions-loss-functions/) |
| **Time** | about 80 minutes for the lesson, 90 for the exercises |
| **Compute** | any computer, or Colab (a graphics card isn't needed) |
| **Install** | nothing on Colab; on your own computer see [pytorch.org](https://pytorch.org/get-started/locally/) |
| **Data** | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), 70,000 pictures (MIT licence, 30 MB, downloaded once) |

## The picture

![Fourteen small pictures of clothes that the network got wrong although it was sure, for example a sandal with a closed shape called a sneaker, and a black dress-like garment labelled trousers.](images/the-most-confident-mistakes.png)

*A first PyTorch network gets 87% of new pictures right. Here it was sure, and wrong.*

## Why it matters

You've built every part of a neural network by hand. PyTorch gives you the same parts, tested, fast, and for any architecture. Everything that follows in this course, from image recognition to language models, is written with it.

## Intuition

You learned to cook from scratch: you know what an egg does in a cake. Now you get a professional kitchen. The machines do the kneading (matrix products), somebody writes down every step (autograd), and a helper brings the ingredients in portions (`DataLoader`). You still decide on the recipe. And when a cake fails, you know where to look.

## Definitions

| Term | Meaning |
|---|---|
| tensor | an array of numbers that can live on a GPU and remember how it was made |
| `requires_grad` | "record what happens to me, I'll need the slope" |
| `loss.backward()` | backpropagation through the recorded graph; adds the slopes to `.grad` |
| `nn.Module` | a class with layers (`__init__`) and a forward pass (`forward`) |
| `Dataset` | knows how many examples there are, and what number `i` is |
| `DataLoader` | shuffles, and packs examples into batches |
| optimizer | changes the weights, using their `.grad` |
| `state_dict` | a dictionary of all weights, for saving |

The four lines of every training loop:

```python
loss = loss_function(net(xb), yb)   # 1. forward
optimizer.zero_grad()               # 2. forget the old slopes
loss.backward()                     # 3. backward
optimizer.step()                    # 4. move the weights
```

## Results from the lesson

| Experiment | Result |
|---|---|
| autograd against your NumPy backpropagation | equal to 16 digits |
| 784 → 128 → 10 network, 101,770 numbers, 5 rounds | 87% of 10,000 new pictures right, after a few seconds on a normal processor |
| easiest and hardest garments | trousers, bags and ankle boots over 95%; T-shirts and shirts about 70% |
| forgotten `zero_grad()` | no error message, but the weights swing like a pendulum |

![A table of truth and answer for ten garments, and a bar chart with the share of right answers. Trousers, bags, ankle boots and sneakers are recognised in about 95 percent of the cases; T-shirt and shirt are often confused.](images/truth-and-answer.png)

*At 28 × 28 pixels, a T-shirt and a shirt look much alike.*

## The playground

| Section | What you do |
|---|---|
| Shapes that fit | see how broadcasting stretches tensors (works without a kernel) |
| The forgotten line | watch a loop without `zero_grad()` (works without a kernel) |
| Clothes in space | rotate what the hidden layer sees (works without a kernel) |
| What does a neuron look for? | weights as pictures (works without a kernel) |
| The shape detective | build a network, read real error messages |
| Your own training | choose size, learning rate and batch size |
| **Train it live** | press ▶ and watch the neurons' patterns and the answers change |
| Quiz | seven questions |

## Exercises

1. A batch of pictures: shapes without loops.
2. Slopes on demand, for any function.
3. A network with any number of layers.
4. A dataset only for shoes.
5. Your own optimizer, compared with `torch.optim.SGD`.
6. Challenge: 87% with at most 60,000 numbers.

## Who does what?

```mermaid
flowchart LR
    DS["Dataset<br>example number i"] --> DL["DataLoader<br>shuffled batches"] -->|"xb, yb"| N["nn.Module<br>forward pass"] -->|scores| L["loss function"]
    L -->|"backward()"| G["slopes<br>in .grad"] --> O["optimizer<br>step()"] -->|"new weights"| N
```

<details>
<summary><b>Deep dive: how does nn.Linear choose its first weights?</b></summary>

In M11-04 you learned the He start: standard deviation $\sqrt{2/n}$ for $n$ inputs. `nn.Linear` does something else, for historical reasons. It draws the weights evenly from

$$\left[-\frac{1}{\sqrt{n}}, \; \frac{1}{\sqrt{n}}\right].$$

An even distribution on $[-a, a]$ has the variance $a^2/3$. So the standard deviation is $1/\sqrt{3n}$, a gain of 0.58, clearly less than the 1.41 for ReLU. In a network with one or two hidden layers, you hardly notice. In a deep one, the signal shrinks to about 40% in each layer. Then set the start yourself:

```python
for layer in net.modules():
    if isinstance(layer, nn.Linear):
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)
```

</details>

## Summary

- Tensors are arrays with two extra powers: devices and autograd.
- `backward()` is the backpropagation you wrote yourself.
- Slopes add up until you call `zero_grad()`.
- Forward, reset, backward, step: the same four lines everywhere.
- Print the shapes of scores and targets before you train.
- Save the `state_dict`, and load with `weights_only=True`.

## Further reading

- PyTorch, [Learn the basics](https://pytorch.org/tutorials/beginner/basics/intro.html): the official tutorial.
- PyTorch, [Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html).
- Adam Paszke and others (2019), [PyTorch: an imperative style, high-performance deep learning library](https://arxiv.org/abs/1912.01703).

## Navigation

← Previous: [M11-04 Activation and loss functions](../04-activation-functions-loss-functions/) · ↑ [M11 Neural Network Foundations](../) · Next: [M11-06 The training loop and optimizers](../06-training-loop-optimizers/) →
