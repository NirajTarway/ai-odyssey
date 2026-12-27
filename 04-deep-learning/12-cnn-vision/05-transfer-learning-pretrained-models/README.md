# Transfer Learning with Pretrained Models

*M12 Computer Vision · Part 4: Deep Learning · Lesson 5 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/05-transfer-learning-pretrained-models/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • use a network trained on ImageNet for your own photos<br>• extract features and train a classic model on them<br>• replace the head, freeze and unfreeze layers<br>• fine-tune with the right learning rates<br>• look at mistakes, save the model and use it again |
| **Before you start** | [M12-03 CNN architectures](../03-cnn-architectures-lenet-resnet/), [M12-04 Data augmentation](../04-data-augmentation/) |
| **Time** | about 60 minutes for the lesson, 75 for the exercises |
| **Compute** | better with a graphics card (free in Colab: T4). It also runs without one, only slower |
| **Data** | 261 photos of bean leaves from Uganda, by the [AI Lab of Makerere University](https://github.com/AI-Lab-Makerere/ibean/) (MIT licence) |

## The picture

![Four curves over six rounds of training with 133 photos: fine-tuned ends at 90%, new head only at about 80%, from zero at 73%, and too large steps below 40%.](images/four-ways-to-train.png)

*133 photos of leaves, the same architecture. The start and the size of the steps make the difference.*

## Why it matters

In practice, nobody has a million labelled photos. You have some hundred. Transfer learning makes that enough. Nearly every image project at work starts this way, from X-rays to scratches on car doors.

## Intuition

You want to hire someone who recognises sick bean plants. Do you take a newborn child, or a biologist who has never seen a bean? Both don't know the answer yet. But the biologist knows how to look: at edges, colours, spots, patterns. A few examples are enough.

A network trained on ImageNet is the biologist. **Feature extraction** means: you use the trained eye as it is, and only teach the new names. **Fine-tuning** means: the eye may adapt a little, too.

## Definitions

| Term | Meaning |
|---|---|
| pretrained network | its weights were already trained, usually on a large public dataset |
| body (backbone) | all layers that turn a photo into a description |
| head | the last layer(s) that turn the description into an answer |
| feature extraction | the body stays frozen, only a new head learns |
| fine-tuning | the body learns as well, with a small learning rate |
| freezing | `weight.requires_grad = False` |
| layer-wise learning rates | the earlier the layer, the smaller its steps |

## Results

Right on 128 test photos (three kinds, so guessing gives 33%), average of three runs:

| Labelled photos | From zero | New head only | Fine-tuned |
|---|---|---|---|
| 15 | 54% | 71% | 76% |
| 30 | 61% | 78% | 86% |
| 133 | 66% | 81% | 90% |
| 1,167 | 82% | 88% | 98% |

Fine-tuning with 30 photos beats training from zero with 1,167.

![Eighteen photos of bean leaves in three rows: with angular leaf spots, with rust, and healthy.](images/three-kinds-of-leaves.png)

## The playground

| Section | What you do |
|---|---|
| A map of the leaves | rotate the photos in 3D, as seen by each stage (works without a kernel) |
| Which stage helps most? | 9 to 133 labelled photos (works without a kernel) |
| The size of the steps | the learning rate makes or breaks it (works without a kernel) |
| How many photos do you need? | 15 to 1,167 (works without a kernel) |
| The switchboard | freeze and unfreeze parts, get the code |
| The bean doctor | change a photo, watch the diagnosis |
| **Fine-tuning, live** | press ▶ and watch the verdicts on new leaves change, with a trained or a random network |
| Quiz | seven questions |

## Exercises

1. A new head for any network.
2. Freeze.
3. Prepare photos of any size.
4. A learning rate for each stage.
5. The network that wasn't frozen (batch norm!).
6. Challenge: 30 labelled leaves.

## Which way?

```mermaid
flowchart TD
    A["your photos"] --> B{"fewer than<br>about 1,000?"}
    B -- yes --> C["1. features + logistic regression<br>= your baseline"]
    C --> D["2. new head with augmentation"]
    D --> E["3. fine-tune with tiny steps"]
    B -- no --> E
    E --> F{"good enough?"}
    F -- no --> G["more photos, or a larger pretrained network"]
    F -- yes --> H["look at the mistakes, then save<br>weights + preparation together"]
```

<details>
<summary><b>Deep dive: why small steps keep the old knowledge</b></summary>

Fine-tuning starts at the pretrained weights $w_0$ and takes $T$ steps with the learning rate $\eta$. With an optimizer like Adam, each weight moves by at most about $\eta$ per step (see [M11-06](../../11-nn-foundations/06-training-loop-optimizers/)). So after $T$ steps

$$|w_T - w_0| \lesssim \eta \, T.$$

In the lesson, $T = 6 \cdot 9 = 54$. The weights of ResNet-18's convolutions typically have a size of about 0.02 to 0.05.

| Learning rate | Largest movement | Compared with the weights |
|---|---|---|
| 0.0001 | 0.005 | small: a correction |
| 0.01 | 0.5 | many times larger: nothing of $w_0$ remains |

Fine-tuning with small steps is therefore a form of regularisation: you search only in the neighbourhood of a good solution. You can also write this down explicitly, with a penalty on the distance to the start: $\text{loss} + \lambda \lVert w - w_0 \rVert^2$. The method is called L2-SP.

</details>

## Summary

- The early layers of a CNN learn things that are useful everywhere: edges, colours, textures.
- Feature extraction: freeze the body, train a new head. Fast, and hard to break.
- Fine-tuning: train everything, with tiny steps for the body. Usually the best result.
- With few photos, both beat training from zero by far.
- Use the same preparation as the original training, and save it with the model.
- Look at the mistakes. A network can be very sure and wrong.

## Further reading

- PyTorch, [Transfer learning for computer vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
- Stanford CS231n, [Transfer learning](https://cs231n.github.io/transfer-learning/).
- Jason Yosinski and others (2014), [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792)
- Simon Kornblith and others (2019), [Do better ImageNet models transfer better?](https://arxiv.org/abs/1805.08974)
- fast.ai, [Practical deep learning for coders](https://course.fast.ai/): the whole course builds on fine-tuning.

## Navigation

← Previous: [M12-04 Data augmentation](../04-data-augmentation/) · ↑ [M12 Computer Vision](../) · Next: [M12-06 Object detection and segmentation](../06-object-detection-segmentation/) →
