# CNN Architectures: LeNet to ResNet

*M12 Computer Vision · Part 4: Deep Learning · Lesson 3 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/03-cnn-architectures-lenet-resnet/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • read a CNN architecture: shapes, weights, calculations<br>• build LeNet, a small VGG and a small ResNet in PyTorch<br>• show that a deeper plain network can get worse, even on the training pictures<br>• explain why the shortcut $f(x) + x$ repairs that<br>• use global average pooling and 1 × 1 convolutions |
| **Before you start** | [M12-02 Convolutions](../02-convolutions/), batch normalisation from [M11-07](../../11-nn-foundations/07-regularization/) |
| **Time** | about 75 minutes for the lesson, 90 for the exercises |
| **Compute** | any computer. In Colab, better with the free graphics card (T4) |
| **Data** | 10,000 pictures of [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), network descriptions from torchvision |

## The picture

![Two charts over five rounds of training. The network with 26 layers stays behind the one with 6 layers, on the training pictures and on the validation set. The same 26 layers with shortcuts are the best.](images/deeper-gets-worse.png)

*Red and green have the same number of weights. The only difference is a plus sign.*

## Why it matters

Convolutions are the bricks, an architecture is the plan of the house. You'll rarely draw a new plan. But you'll choose one for every vision project, and then you should know what you're paying for. And the most important idea of this lesson, the shortcut, is part of every large language model today.

## Intuition

Thirty people in a row pass on a message by whispering. At the end, little of it is left. Now each person also gets the original message on paper, and only adds a remark. Now nothing gets lost, however long the row is.

That's the step from a plain deep network to a **residual network**: each block adds a small correction to what it received.

## Definitions

| Term | Meaning |
|---|---|
| architecture | the plan of a network: which layers, how wide, connected how |
| block | a group of layers that is repeated, such as convolution, batch norm, ReLU, twice |
| residual block | $\text{out} = f(x) + x$ |
| shortcut (skip connection) | the way of $x$ around the layers |
| 1 × 1 convolution | mixes the channels of one pixel, changes the number of channels |
| global average pooling | each feature map becomes one number: its average |
| ImageNet | 1.2 million training photos in 1,000 classes, the classic test |

![Two charts over five rounds of training. The network with 26 layers stays behind the one with 6 layers, on the training pictures and on the validation set. The same 26 layers with shortcuts are the best.](images/deeper-gets-worse.png)

*Red and green have the same number of weights. The only difference is a plus sign.*

## Results from the lesson

Which plan is best? Trained with 8,000 pictures for 6 rounds (guessing gives 10%):

| Network | Weights | Right |
|---|---|---|
| LeNet (1998) | 62,006 | about 49% |
| small VGG | 72,954 | about 65% |
| small ResNet | 78,042 | about 62% |

With so few layers, the shortcut has nothing to repair. With 26 layers, it makes the difference: 35% without, 53% with shortcuts (5 rounds, smaller maps).

And data beats architecture: a wider ResNet with all 50,000 training pictures reached **87.2%** on the official test pictures.

![Twelve networks on ImageNet from 2012 to 2022, by number of weights and share of right answers. EfficientNet-B0 with 5 million weights beats VGG-16 with 138 million.](images/more-weights-are-not-the-point.png)

*Ten years of ImageNet. Large circles need many calculations per picture. The progress came from better plans, not from more weights.*

## The playground

| Section | What you do |
|---|---|
| The universe of networks | rotate twelve famous networks in 3D (works without a kernel) |
| Where are the weights? | look inside VGG, ResNet and others (works without a kernel) |
| The race of depths | 6 to 38 layers, with and without shortcuts (works without a kernel) |
| The way of the message | watch the slopes disappear (works without a kernel) |
| The architect's table | design a network, get the bill at once |
| Pull out a block | does the network survive? |
| Quiz | seven questions |

## Exercises

1. The bill: compare kernels and heads.
2. Build the original LeNet-5.
3. A residual block that fits everywhere.
4. Trace the shapes through a network.
5. The cheap convolution of MobileNet.
6. Challenge: as good as possible with 45,000 weights.

## A residual block

```mermaid
flowchart LR
    X["x"] --> C1["convolution 3 x 3<br>batch norm, ReLU"] --> C2["convolution 3 x 3<br>batch norm"] --> P(("+"))
    X -- "shortcut (1 x 1 convolution<br>if the shape changes)" --> P --> R["ReLU"] --> O["out"]
```

<details>
<summary><b>Deep dive: why the plus sign keeps the slopes alive</b></summary>

Take a chain of $L$ blocks with one number each. In a **plain** network, $x_{l+1} = f_l(x_l)$. By the chain rule ([M11-03](../../11-nn-foundations/03-backpropagation-step-by-step/)):

$$\frac{\partial \text{loss}}{\partial x_0} = \frac{\partial \text{loss}}{\partial x_L} \cdot f_1' \cdot f_2' \cdots f_L'$$

If each factor is about 0.3, 24 of them give $0.3^{24} \approx 3 \cdot 10^{-13}$. Nothing arrives.

In a **residual** network, $x_{l+1} = x_l + f_l(x_l)$, and each factor becomes $1 + f_l'$:

$$\frac{\partial \text{loss}}{\partial x_0} = \frac{\partial \text{loss}}{\partial x_L} \cdot (1 + f_1')(1 + f_2') \cdots (1 + f_L')$$

Multiply it out: there's a 1 (the way through all shortcuts), plus all the products with one, two, ... of the $f'$. So there are $2^L$ ways from the loss to the first layer, and short ones among them. Small $f'$ no longer block anything.

Batch norm alone also keeps the slopes from vanishing at the start. Still, plain networks with batch norm got worse with depth, on the training pictures too. The authors of ResNet concluded that the difficulty lies in the optimisation itself: it's hard for several layers with bends to learn "change nothing", and easy to learn $f(x) = 0$.

</details>

## Summary

- The basic pattern since 1998: convolution, bend, shrink. The maps get smaller, their number grows.
- VGG: many 3 × 3 kernels instead of a few large ones.
- Very deep plain networks are hard to train, even on the training pictures.
- ResNet: out = f(x) + x. The block learns the change, and the slopes have a free way back.
- Global average pooling replaces the huge fully connected layers.
- Weights cost memory, calculations cost time. Look at both.

## Further reading

- Kaiming He and others (2015), [Deep residual learning for image recognition](https://arxiv.org/abs/1512.03385): the ResNet paper, very readable.
- Karen Simonyan, Andrew Zisserman (2014), [Very deep convolutional networks](https://arxiv.org/abs/1409.1556): VGG.
- Ross Wightman and others (2021), [ResNet strikes back](https://arxiv.org/abs/2110.00476): how much the training recipe matters.
- Dive into Deep Learning, [Modern convolutional neural networks](https://d2l.ai/chapter_convolutional-modern/index.html).
- Torchvision, [Models and pre-trained weights](https://docs.pytorch.org/vision/stable/models.html): all networks with their numbers.

## Navigation

← Previous: [M12-02 Convolutions](../02-convolutions/) · ↑ [M12 Computer Vision](../) · Next: [M12-04 Data augmentation](../04-data-augmentation/) →
