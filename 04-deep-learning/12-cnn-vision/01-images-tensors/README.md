# Images as Tensors

*M12 Computer Vision · Part 4: Deep Learning · Lesson 1 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/01-images-tensors/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/01-images-tensors/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/01-images-tensors/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/01-images-tensors/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read a photo as a block of numbers<br>• put channels, rows and columns into the right order<br>• calculate with pictures without the overflow trap<br>• cut, shrink and standardise pictures with torchvision<br>• explain why fully connected networks are a poor choice for pictures |
| **Before you start** | [M11-05 PyTorch basics](../../11-nn-foundations/05-pytorch-basics/) |
| **Time** | about 60 minutes for the lesson, 60 for the exercises |
| **Compute** | any computer, or Colab (a graphics card isn't needed) |
| **Data** | two photos from scikit-learn (by Daniel Buechele and vultilion, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)), 10,000 pictures of [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (24 MB, loaded when needed) |

## The picture

![A small photo of a car, the same photo with all pixels shuffled, and the photo moved by 8 pixels. A curve shows that the share of right answers falls from 43% to about 30% when the pictures are moved by up to 10 pixels.](images/blind-for-neighbours.png)

*For a fully connected network, the shuffled car is just as easy as the real one, but the moved car is harder.*

## Why it matters

Most bugs in computer vision happen before the network: swapped colours, mixed-up axes, a wrong scale. They give no error message. The network just gets worse. If you know how a picture is stored, you see these bugs at once.

## Intuition

Look at a television with a magnifying glass: you see thousands of tiny red, green and blue lamps. A digital photo is the list of their brightness values. A picture with 1,000 × 1,000 pixels is a list of three million numbers. Nothing in this list says "cat". Finding the cat is the job of the network.

## Definitions

| Term | Meaning |
|---|---|
| pixel | one point of the picture, with one number per channel |
| channel | one layer of the picture: red, green or blue; grey pictures have only one |
| (H, W, C) | height, width, channels: the order in NumPy, Pillow and Matplotlib |
| (N, C, H, W) | batch, channels, height, width: the order in PyTorch |
| `uint8` | whole numbers from 0 to 255, one byte each |
| standardising | $x' = (x - \mu_c) / \sigma_c$, with the mean and spread of each channel $c$ |
| aliasing | jagged lines that appear if you shrink a picture without averaging |

![The flower photo as three grey pictures for red, green and blue. The orange petals are bright in red, medium in green, dark in blue. Below: the same channels in colour, and the photo with red and blue swapped, which makes the flower blue.](images/three-channels-make-a-photo.png)

*Three grey pictures make one photo. In the wrong order, an orange dahlia turns blue.*

## Results from the lesson

A fully connected network, trained with 8,000 pictures of CIFAR-10 (ten kinds, so guessing gives 10%):

| Pictures | Right answers |
|---|---|
| normal | 43% |
| all pixels shuffled in the same way | 43% |
| moved by 8 pixels | 31% |

The network doesn't know which pixels are neighbours, and it has to learn everything again for each place.

## The playground

| Section | What you do |
|---|---|
| A flower as a mountain | rotate the brightness of a photo in 3D (works without a kernel) |
| The colour mixer | switch the channels on and off (works without a kernel) |
| How few pixels are enough? | shrink a photo step by step (works without a kernel) |
| Move the picture | see how a shift confuses the network (works without a kernel) |
| Brightness, contrast and number types | fall into the overflow trap |
| The preparation line | resize, cut, standardise |
| Quiz | seven questions |

## Exercises

1. How large is a batch?
2. From bytes to a batch.
3. Standardise, and undo it.
4. Brighter, without the trap.
5. Shrink with averages.
6. Challenge: the mystery tensor.

## From the file to the network

```mermaid
flowchart LR
    F["file<br>(JPEG, PNG)"] --> L["load, turn upright,<br>RGB"] --> A["uint8<br>(H, W, 3)"] --> P["permute<br>(3, H, W)"] --> R["resize, cut<br>one size for all"] --> C["float32<br>0 to 1"] --> S["standardise<br>each channel"] --> B["stack<br>(N, 3, H, W)"] --> N["network"]
```

<details>
<summary><b>Deep dive: why a fully connected network can't see that pixels are shuffled</b></summary>

The first layer calculates $z = Wx + b$. Shuffling the pixels is a multiplication with a permutation matrix $P$: it contains a single 1 in each row and column, and zeros everywhere else. So the shuffled picture is $x' = Px$.

Take the weights $W' = W P^{\top}$. Since $P^{\top} P = I$,

$$W' x' + b = W P^{\top} P x + b = W x + b.$$

So for every network on normal pictures, there's a network on shuffled pictures that gives exactly the same answers. Its weights are just shuffled, too. The random starting weights are equally likely in any order. And the slopes are shuffled in the same way: gradient descent finds the shuffled solution as easily as the normal one.

Mathematicians say: the learning is **invariant** under permutations. To use the knowledge "neighbours belong together", we have to build it into the network. That's what convolutions do.

</details>

## Summary

- A picture is a block of numbers. NumPy: (height, width, channels). PyTorch: (batch, channels, height, width).
- Convert first, then calculate: `float32` between 0 and 1, then standardise each channel.
- Change the order of axes with `permute`, and draw the result after every step.
- Shrink with averaging, not by leaving out pixels.
- A fully connected network ignores neighbourhoods, starts over at each place, and needs far too many weights.

## Further reading

- torchvision, [Getting started with transforms v2](https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_getting_started.html).
- Alex Krizhevsky (2009), [Learning multiple layers of features from tiny images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf): the report behind CIFAR-10.
- Pillow, [Tutorial](https://pillow.readthedocs.io/en/stable/handbook/tutorial.html).
- Stanford, [CS231n: Deep learning for computer vision](https://cs231n.github.io/).

## Navigation

← Previous: [M11-08 Debugging and monitoring training](../../11-nn-foundations/08-debugging-monitoring-training/) · ↑ [M12 Computer Vision](../) · Next: [M12-02 Convolutions](../02-convolutions/) →
