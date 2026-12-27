# Debugging and Monitoring Training

*M11 Neural Network Foundations · Part 4: Deep Learning · Lesson 8 of 8*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/08-debugging-monitoring-training/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/08-debugging-monitoring-training/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/08-debugging-monitoring-training/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/11-nn-foundations/08-debugging-monitoring-training/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • find bugs that give no error message, with four quick checks<br>• read the size of slopes and steps in each layer<br>• write logs for TensorBoard<br>• recognise results that are too good to be true |
| **Before you start** | [M11-05 PyTorch basics](../05-pytorch-basics/), [M11-06 The training loop](../06-training-loop-optimizers/) |
| **Time** | about 75 minutes for the lesson, 100 for the exercises |
| **Compute** | any computer, or Colab (a graphics card isn't needed) |
| **Data** | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT licence, 30 MB, downloaded once), with bugs planted on purpose |

## The picture

![Left: training losses of nine networks; the healthy one falls to 0.45, two sick ones get stuck at 1.7 and 1.1, the others stay near 2.3 or explode. Right: bars with 83% right for the healthy network, 79% and 62% for patients E and F, and between 9 and about 20% for the others.](images/eight-patients-no-error.png)

*Eight networks with one bug each. None of them gives an error message, and two look almost normal.*

## Why it matters

A normal program with a bug crashes. A neural network with a bug trains, shows a falling loss, and is worse than it should be. Many people then blame the data, or the task. In our experiment, a network with a superfluous softmax still gets 79% right instead of 83%. Without a comparison, nobody would notice.

## Intuition

A doctor doesn't start with an operation. They measure temperature and pulse first: quick, cheap, and good at telling "healthy" from "sick". You do the same with every new network, before the long training.

## The four checks

| Check | How | Finds |
|---|---|---|
| 1. Look at a batch | draw it and print shape, mean and spread, directly before the network | wrong labels, wrong scale |
| 2. The first loss | should be ln(number of classes): 2.30 for 10 classes | wrong scale, bad starting weights |
| 3. Overfit one batch | train on the same 64 examples; the loss must go to 0 | bugs in the learning code |
| 4. Who influences whom? | example 1 must not change the answer for example 0 | wrong reshapes |

![A table with nine rows and five columns. The healthy network passes all checks. Each of the eight patients raises at least one alarm: shuffled labels only in the label check, the wrong reshape only in the influence check, four bugs in the learning code only in the one-batch check.](images/which-check-finds-which-bug.png)

*Eight common bugs and the checks that find them. No check finds everything, but together they miss none of these.*

## Definitions

| Term | Meaning |
|---|---|
| gradient norm | the size of all slopes together: square, add up, take the root |
| gradient clipping | if the gradient norm is above a limit, shorten all slopes by the same factor |
| silent (dead) neuron | a ReLU neuron that gives 0 for every example, and therefore no longer learns |
| data leakage | information from the validation set reaches the training, or the other way round |
| TensorBoard | a tool that draws the logged numbers of many runs side by side |
| `nan` | "not a number": the result of an explosion or a forbidden calculation |

## The playground

| Section | What you do |
|---|---|
| Name the disease | diagnose eight mystery cases (works without a kernel) |
| The mountain of slopes | rotate the slopes of eight layers in 3D (works without a kernel) |
| Learning by heart, live | watch 16 pictures being learned (works without a kernel) |
| The beautiful lie | add copies to the validation set (works without a kernel) |
| The clinic | order checks for a secret patient, then decide |
| The brake | learning rate and gradient clipping |
| **The control room, live** | press ▶ and watch the instruments of a healthy or a sick network |
| Quiz | seven questions |

## Exercises

1. What should the first loss be?
2. The one-batch test as a function.
3. Measure and clip the slopes.
4. Repair a training with four bugs.
5. An alarm for mixed-up examples.
6. Challenge: clean up a data set after an accident.

## The order of the checks

```mermaid
flowchart TD
    A["Look at a batch:<br>pictures, labels, shape, mean, spread"] --> B{"First loss near<br>ln(classes)?"}
    B -->|no| B1["Scale of the inputs?<br>Starting weights?"]
    B -->|yes| C{"One batch<br>learned by heart?"}
    C -->|no| C1["Learning code: zero_grad, optimizer,<br>softmax, last layer, learning rate"]
    C -->|yes| D{"Each answer depends<br>on its own example?"}
    D -->|no| D1["reshape, view, transpose"]
    D -->|yes| E["Start the real training,<br>watch slopes and steps"] --> F{"Result too good?"}
    F -->|yes| F1["Search for leakage"]
    F -->|no| G["Now improve it,<br>one change at a time"]
```

<details>
<summary><b>Deep dive: why the loss of patient E gets stuck at 1.46</b></summary>

`cross_entropy` applies a softmax itself. If the network already ends with a softmax, its "scores" $p_k$ lie between 0 and 1. Even a perfect answer is only $p_{\text{right}} = 1$ and all others 0. The second softmax makes

$$q_{\text{right}} = \frac{e^1}{e^1 + 9 e^0} = \frac{2.718}{11.718} \approx 0.232$$

out of it. So the smallest possible loss for 10 classes is

$$-\ln 0.232 = \ln(e + 9) - 1 \approx 1.461.$$

The slopes suffer as well: they pass through two softmax functions, and the first one is flat as soon as the network is fairly sure. So learning gets slow. The order of the classes stays right, though. That's why the accuracy still looks almost normal.

</details>

## Summary

- Neural networks fail silently. A falling loss proves little.
- Look at the batch directly before the network: pictures, labels, shape, mean and spread.
- The first loss should be ln(number of classes).
- One batch must be learned by heart. Otherwise the learning code has a bug.
- Example 0 must not influence the answer for example 1.
- Record the slopes and steps of each layer.
- Too good to be true usually isn't true: look for leakage.

## Further reading

- Andrej Karpathy (2019), [A recipe for training neural networks](https://karpathy.github.io/2019/04/25/recipe/): the classic on this topic.
- Google, [Deep learning tuning playbook](https://github.com/google-research/tuning_playbook).
- PyTorch, [How to use TensorBoard with PyTorch](https://docs.pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html).
- Sayash Kapoor, Arvind Narayanan (2022), [Leakage and the reproducibility crisis in ML-based science](https://arxiv.org/abs/2207.07048): leaks found in hundreds of papers.

## Navigation

← Previous: [M11-07 Regularization](../07-regularization/) · ↑ [M11 Neural Network Foundations](../) · Next: [M12-01 Images as tensors](../../12-cnn-vision/01-images-tensors/) →
