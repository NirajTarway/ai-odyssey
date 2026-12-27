# Convolutions

*M12 Computer Vision · Part 4: Deep Learning · Lesson 2 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/02-convolutions/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/02-convolutions/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/02-convolutions/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/02-convolutions/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • slide a kernel over a picture, by hand and with PyTorch<br>• find edges, blur and sharpen with nine numbers<br>• calculate output sizes with padding and stride<br>• explain feature maps, pooling and the receptive field<br>• show why a convolutional network beats a fully connected one on pictures |
| **Before you start** | [M12-01 Images as tensors](../01-images-tensors/) |
| **Time** | about 75 minutes for the lesson, 90 for the exercises |
| **Compute** | any computer, or Colab (a graphics card isn't needed) |
| **Data** | a photo from scikit-learn (by Daniel Buechele, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)), 10,000 pictures of [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) |

## The picture

![A picture of numbers with a dark left and a bright right side, a kernel with -1, 0, 1 in each row, and the result: 27 along the edge from dark to bright, 0 on even areas, negative numbers where it gets dark again.](images/a-window-slides.png)

*Multiply the window by the kernel and add up: nine numbers find every vertical edge.*

## Why it matters

A cat is a cat, whether it sits on the left or on the right. And whether a pixel belongs to an eye depends on its neighbours, not on a pixel at the other end of the picture. The convolution builds both facts into the network. It made computer vision work, and it's still at the heart of phones, cars and medical devices.

## Intuition

You look for a word in a book with a small paper window that shows only a few letters. You slide it over the page, line by line, and at each place you ask the same question: "Is it here?" You don't need to learn a new way of reading for each page corner.

The kernel is the question. The feature map is the page with all the places marked where the answer was yes.

## Definitions

| Term | Meaning |
|---|---|
| kernel (filter) | a small table of weights, often 3 × 3 per input channel |
| convolution | $\text{out}[i, j] = \sum_{a, b} \text{kernel}[a, b] \cdot \text{picture}[i + a, j + b]$ |
| feature map | the result of one kernel: where is its pattern? |
| padding $p$ | a frame of zeros around the picture |
| stride $s$ | how many pixels the window moves per step |
| output size | $\lfloor (n + 2p - k) / s \rfloor + 1$ |
| max pooling | keep the largest number of each block |
| receptive field | the part of the picture that can influence one neuron |

![The photo of a Chinese pavilion and seven results: vertical edges, horizontal edges, blur, sharpen, outline, emboss, and the strength of all edges.](images/nine-numbers-change-a-photo.png)

*One photo, six kernels with nine numbers each. The last picture combines the vertical and horizontal edges.*

## Results from the lesson

Trained with 8,000 pictures of CIFAR-10 (guessing gives 10%):

| Network | Weights | Normal | Pixels shuffled | Moved by 8 pixels |
|---|---|---|---|---|
| fully connected | 789,258 | 43% | 43% | about 31% |
| convolutional | 24,234 | about 51% | 28% | about 47% |

And a layer that only sees a photo and its edge picture discovers the edge kernel -1, 0, 1, -2, 0, 2, -1, 0, 1 by itself.

## The playground

| Section | What you do |
|---|---|
| The window on its way | follow a convolution step by step (works without a kernel) |
| Nine kernels, one photo | choose one, see its effect (works without a kernel) |
| Feature maps as landscapes | rotate them in 3D (works without a kernel) |
| How far does a neuron see? | add layers (works without a kernel) |
| **Backprop through a window** | ▶ see how a shared weight collects its blame (works without a kernel) |
| **Watch a CNN learn** | ▶ kernels, feature maps, slopes and test, act by act (works without a kernel) |
| **Train a CNN live** | ▶ really trains: change the photo at any time |
| Your own kernel | set nine numbers with sliders |
| Padding, stride, dilation | see where the window stops |
| Quiz | seven questions |

## Exercises

1. Follow a picture through a network.
2. Your own convolution, with padding and stride.
3. Design kernels.
4. Max pooling without loops.
5. A layer with many channels.
6. Challenge: find the crosses hidden in the noise.

## A small convolutional network

```mermaid
flowchart LR
    P["picture<br>3 x 32 x 32"] --> C1["16 kernels<br>16 x 32 x 32"] --> M1["pooling<br>16 x 16 x 16"] --> C2["32 kernels<br>32 x 16 x 16"] --> M2["pooling<br>32 x 8 x 8"] --> C3["64 kernels<br>64 x 8 x 8"] --> A["average<br>of each map: 64"] --> L["linear layer<br>10 scores"]
```

The maps get smaller, and there are more of them: less "where", more "what".

<details>
<summary><b>Deep dive: a convolution is a fully connected layer with two restrictions</b></summary>

Take a row of 5 pixels and a kernel $(a, b, c)$. The convolution can be written as a matrix:

$$\begin{pmatrix} a & b & c & 0 & 0 \\ 0 & a & b & c & 0 \\ 0 & 0 & a & b & c \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \\ x_5 \end{pmatrix}$$

That's a fully connected layer with 15 weights, under two conditions:

1. **Only neighbours count:** most weights are fixed at 0.
2. **Shared weights:** the same $a, b, c$ in each row.

So 3 free weights remain instead of 15. Since the network is a special case, it can't represent more than a fully connected one. It learns better because it can represent **less**: the wrong solutions are ruled out from the start.

From the second condition follows the property that we measured. Let $T$ be "move by one pixel". Then, apart from the borders,

$$\text{conv}(T x) = T \, \text{conv}(x).$$

If the picture moves, the feature map moves along (**equivariance**). The average over the whole map at the end no longer depends on the place (**invariance**).

</details>

## Summary

- A convolution slides a small kernel over the picture: multiply, add up, move on.
- The same weights are used at each place. So there are few of them, and a pattern is found wherever it is.
- A kernel is a pattern detector, a feature map shows where the pattern is.
- New side = (n + 2p - k) / s + 1, rounded down. Kernel 3 with padding 1 keeps the size.
- Pooling shrinks the maps and makes small movements unimportant.
- Deeper layers see larger parts of the picture.

## Further reading

- 3Blue1Brown (2022), [But what is a convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA): a video with beautiful animations.
- Stanford CS231n, [Convolutional neural networks](https://cs231n.github.io/convolutional-networks/).
- Vincent Dumoulin, Francesco Visin (2016), [A guide to convolution arithmetic](https://arxiv.org/abs/1603.07285): padding and stride in pictures.
- Dive into Deep Learning, [Convolutional neural networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html).

## Navigation

← Previous: [M12-01 Images as tensors](../01-images-tensors/) · ↑ [M12 Computer Vision](../) · Next: [M12-03 CNN architectures](../03-cnn-architectures-lenet-resnet/) →
