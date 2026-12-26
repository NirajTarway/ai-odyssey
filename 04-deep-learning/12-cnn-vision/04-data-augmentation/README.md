# Data Augmentation

*M12 Computer Vision · Part 4: Deep Learning · Lesson 4 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/04-data-augmentation/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/04-data-augmentation/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/04-data-augmentation/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/04-data-augmentation/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • turn one picture into thousands with torchvision.transforms.v2<br>• write flips, shifts and light changes for whole batches<br>• build separate pipelines for training and testing<br>• measure how augmentation reduces overfitting<br>• recognise changes that make a label wrong<br>• use MixUp, CutMix and test-time augmentation |
| **Before you start** | [M12-03 CNN architectures](../03-cnn-architectures-lenet-resnet/), overfitting from [M11-07](../../11-nn-foundations/07-regularization/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab (faster with a graphics card) |
| **Data** | 2,000 pictures of [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) for training, a photo and handwritten digits from scikit-learn |

## The picture

![Two charts over 30 rounds of training. Without augmentation the network gets 100% of the training pictures and about 59% of the validation pictures right. With augmentation it's about 78% and 63%, and the gap is much smaller.](images/the-gap-shrinks.png)

*The same 2,000 pictures: augmentation makes learning by heart impossible, and the network gets better on new pictures.*

## Why it matters

Labelled pictures are expensive. But a car stays a car if you mirror the photo, move it a little or make it darker. Augmentation turns this knowledge into training data, for free. Nearly every good vision model is trained with it.

## Intuition

A child learns the word "cup" from one cup. But the child sees it from all sides, in the sun and in the shade, half hidden behind a plate. Without that, it might believe that a cup is "the thing with the handle on the right".

A network with 2,000 fixed photos is in exactly this situation. Augmentation walks around the cup.

## Definitions

| Term | Meaning |
|---|---|
| data augmentation | random changes of the training data that keep the label true |
| geometric changes | flip, crop, shift, rotate: place and direction don't matter |
| photometric changes | brightness, contrast, blur, noise: light and camera don't matter |
| MixUp | $\tilde{x} = \lambda x_i + (1 - \lambda) x_j$, and the same for the labels |
| CutMix | paste a piece of one picture into another, mix the labels by area |
| test-time augmentation | average the answers for several versions of a picture |

![Two charts over 30 rounds of training. Without augmentation the network gets 100% of the training pictures and about 59% of the validation pictures right. With augmentation it's about 78% and 63%, and the gap is much smaller.](images/the-gap-shrinks.png)

*2,000 pictures, the same network, the same number of rounds. The grey gap is overfitting.*

## Results from the lesson

Right answers on 2,000 new pictures of CIFAR-10 (small network, 30 rounds, average of two runs):

| Recipe | 2,000 training pictures |
|---|---|
| no augmentation | 59% |
| light (brightness, contrast) | 60% |
| shift | 61% |
| flip | 63% |
| flip, shift | 63% |
| flip, shift, light, erase | 61% |
| upside down | 55% (worse!) |

And how much is it worth in pictures?

| Training pictures | Without | Flip and shift, 30 rounds | Flip and shift, 100 rounds |
|---|---|---|---|
| 500 | 46% | 46% | 48% |
| 2,000 | 59% | 63% | 67% |
| 8,000 | 69% | 77% | 79% |

Augmentation needs patience: the task gets harder, so the network needs more rounds.

![A photo of a Chinese pavilion and nine changed versions: flipped, cropped, rotated, with other colours, grey, blurred, in perspective, with noise, and with a black rectangle.](images/one-photo-many-versions.png)

## The playground

| Section | What you do |
|---|---|
| How far can you go? | make eight changes stronger (works without a kernel) |
| From points to clouds | rotate the space of pictures in 3D (works without a kernel) |
| The race of recipes | compare seven recipes (works without a kernel) |
| Augmentation or more data? | 500 to 8,000 pictures (works without a kernel) |
| Your own recipe | mix changes with sliders, copy the code |
| The stress test | move, turn and darken the pictures. Which network holds? |
| Quiz | seven questions |

## Exercises

1. Count the versions.
2. Is the label still true?
3. Cut out a square.
4. Repair a pipeline with four mistakes.
5. MixUp by hand.
6. Challenge: 100 labelled digits.

## Two pipelines

```mermaid
flowchart LR
    T["training pictures"] --> A["crop, flip, light<br>new random numbers each time"] --> N1["normalise"] --> F["train the network"]
    V["validation pictures"] --> N2["normalise"] --> M["measure"]
    F --> M
```

<details>
<summary><b>Deep dive: what augmentation does to the loss</b></summary>

Normally, you minimise the average loss over $n$ pictures:

$$\frac{1}{n} \sum_{i=1}^{n} \text{loss}(f(x_i), y_i)$$

With a random change $T$, you minimise

$$\frac{1}{n} \sum_{i=1}^{n} \mathbb{E}_T \big[ \text{loss}(f(T x_i), y_i) \big]$$

So each point is replaced by a cloud, and the network must give the same answer on the whole cloud. For a small random change $T x = x + \varepsilon$ with mean 0 and variance $\sigma^2$, and the squared error, you can work it out (first-order approximation):

$$\mathbb{E}\big[(f(x + \varepsilon) - y)^2\big] \approx (f(x) - y)^2 + \sigma^2 \lVert \nabla f(x) \rVert^2$$

The second term punishes a network that reacts strongly to small changes of the picture. It's a penalty like weight decay in [M11-07](../../11-nn-foundations/07-regularization/), but one that is made for this data.

This also shows the danger: if $T$ leads to pictures with another true label, the network is punished for being right.

</details>

## Summary

- Augmentation creates new versions of the training pictures while the training runs. The label stays the same.
- It teaches the network what doesn't matter: place, direction, light.
- The gap between training and validation shrinks, because learning by heart no longer works.
- Training: random changes. Validation and test: none.
- Allowed is only what keeps the label true, and what could happen in reality.
- With augmentation, train longer.

## Further reading

- PyTorch, [Getting started with transforms v2](https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_getting_started.html).
- PyTorch, [Illustration of transforms](https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_illustrations.html): all of them in pictures.
- Connor Shorten, Taghi Khoshgoftaar (2019), [A survey on image data augmentation for deep learning](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-019-0197-0).
- Hongyi Zhang and others (2017), [mixup: Beyond empirical risk minimization](https://arxiv.org/abs/1710.09412).
- Sangdoo Yun and others (2019), [CutMix](https://arxiv.org/abs/1905.04899).

## Navigation

← Previous: [M12-03 CNN architectures](../03-cnn-architectures-lenet-resnet/) · ↑ [M12 Computer Vision](../) · Next: [M12-05 Transfer learning](../05-transfer-learning-pretrained-models/) →
