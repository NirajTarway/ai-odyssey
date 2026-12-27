# Visualising What CNNs Learn

*M12 Computer Vision · Part 4: Deep Learning · Lesson 7 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/07-visualizing-what-cnns-learn/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • look at kernels and feature maps<br>• let a channel paint what it likes<br>• write Grad-CAM: which places decided the answer?<br>• check a heat map by covering parts of the photo<br>• catch a network that takes a shortcut, and cure it |
| **Before you start** | [M12-05 Transfer learning](../05-transfer-learning-pretrained-models/) |
| **Time** | about 60 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. The slowest cells take up to a minute |
| **Data** | five photos from [COCO](https://cocodataset.org/) (CC BY 2.0, photographers below), bean leaves from the [AI Lab of Makerere University](https://github.com/AI-Lab-Makerere/ibean/) (MIT licence) |

## The picture

![Heat maps for five leaves with leaf spot and a yellow label in the corner. The network trained with clean photos looks at the leaf, the one trained with labels looks at the label.](images/where-the-cheater-looks.png)

*Both networks say "leaf spot", and both are right. But only the upper one has looked at the leaf.*

## Why it matters

A network was supposed to find pneumonia in X-ray pictures. In its own hospital, it was excellent, elsewhere much worse. The reason: it had learned to recognise the hospital, from a small metal marker in the picture. Nobody would have seen that in the accuracy. A picture of **where the network looks** shows it at once.

## Intuition

A pupil always solves the exercises correctly. Is the pupil good at maths, or are the solutions printed on the back of the page? The marks alone don't tell you. You have to watch where the pupil looks.

## Definitions

| Term | Meaning |
|---|---|
| feature map | what one channel answers at each place: bright = pattern found |
| activation maximisation | change a picture until one channel answers as strongly as possible |
| saliency map (heat map) | shows how much each place counts for an answer |
| Grad-CAM | a heat map from the maps of the last stage, weighted by their influence on one answer |
| occlusion | cover one part after the other, and see how much the score falls |
| hook | a function that PyTorch calls when a layer has finished |
| shortcut learning | the network uses a hint that only exists in your collection |

![Grad-CAM for a photo of a street and a dog at a laptop. For "cab", the yellow taxi glows, for "trolleybus" the fronts of the buses, for "Doberman" the head of the dog.](images/one-photo-several-questions.png)

*One photo, several questions: the heat map belongs to one answer, not to the photo.*

## Five ways to look inside

| Method | Question | Needs |
|---|---|---|
| kernels | what do the first weights look like? | nothing, and only useful for the first layer |
| feature maps | what did each channel find in this photo? | one forward pass |
| activation maximisation | what does a channel like? | some hundred small steps |
| Grad-CAM | which places speak for this answer? | one forward and one backward pass |
| occlusion | what happens without this place? | one pass per place, works with any model |

## The experiment

A yellow label lies next to every plant with leaf spot, but only in the training collection:

| Trained with | Its own test set | Photos without labels | Leaf spot found |
|---|---|---|---|
| clean photos | 89% | 89% | 88% |
| labels on leaf spot | **96%** | 79% | **49%** |

The cheater has the better test result, and misses half of the sick plants. In the lesson, you'll see its heat map, and two cures.

```mermaid
flowchart TD
    A["good accuracy on your test set"] --> B["heat maps of right answers<br>AND of mistakes"]
    B --> C{"does it look<br>at the object?"}
    C -- yes --> D["check with covering,<br>then with photos from another place"]
    C -- no --> E["which hint is it?<br>label, border, background, camera"]
    E --> F["new photos without the hint,<br>or hide it, or give it to all kinds"]
    F --> A
```

## The playground

| Section | What you do |
|---|---|
| The heat mountain | rotate the photo as a 3D landscape of importance (works without a kernel) |
| One photo, many answers | what speaks for each answer? (works without a kernel) |
| What does a kernel see? | 15 kernels and their view of a street (works without a kernel) |
| The cheater | 90 trainings: how much of a hint is enough? (works without a kernel) |
| The microscope | any photo, any stage, any channel |
| Cover it up | move a grey square, watch the answers change |
| **The cheater, live** | press ▶ and watch the network's gaze move from the shape to the hint |
| Quiz | seven questions |

## Exercises

1. Catch what flows through (hooks).
2. From a field of the map to the photo.
3. Grad-CAM from zero.
4. Cover and measure.
5. The label test: find the cheater.
6. Challenge: is my heat map better than chance?

<details>
<summary><b>Deep dive: the formula of Grad-CAM</b></summary>

Let $A^k$ be map number $k$ of the last stage, with $Z$ fields, and $s_c$ the score of kind $c$ before the softmax. The importance of a channel is the average gradient, and the heat map is the weighted sum:

$$\alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial s_c}{\partial A^k_{ij}}, \qquad L^c = \text{ReLU}\Big(\sum_k \alpha_k^c A^k\Big).$$

**Why does this make sense?** ResNet ends with an average over all places and one linear layer. So the score is

$$s_c = \sum_k w_k^c \, \frac{1}{Z}\sum_{i,j} A^k_{ij} + b_c = \frac{1}{Z} \sum_{i,j} \Big(\sum_k w_k^c A^k_{ij}\Big) + b_c.$$

The score is therefore the average of a map: $\sum_k w_k^c A^k_{ij}$ is exactly what place $(i, j)$ contributes. And since $\partial s_c / \partial A^k_{ij} = w_k^c / Z$, we get $\alpha_k^c = w_k^c / Z$: up to a constant factor and the ReLU, Grad-CAM on the last stage **is** this contribution. For earlier stages and other networks, it's only an approximation.

**A test for explanations:** replace the weights of the network by random numbers. An honest heat map must change completely. Some popular methods hardly change: they only show the edges in the photo ([Adebayo and others, 2018](https://arxiv.org/abs/1810.03292)). Grad-CAM passes this test.

</details>

## Summary

- First layer: edges and colours. Later: textures, parts, things.
- Grad-CAM shows which places speak for one answer.
- Check a heat map: cover the hot places, and the score must fall.
- Networks take shortcuts. Your own test set can't reveal them.
- Look at the mistakes first, and test with photos from another place.

## Further reading

- Ramprasaath Selvaraju and others (2016), [Grad-CAM](https://arxiv.org/abs/1610.02391).
- Chris Olah and others (2017), [Feature visualization](https://distill.pub/2017/feature-visualization/): beautiful interactive article.
- Matthew Zeiler and Rob Fergus (2013), [Visualizing and understanding convolutional networks](https://arxiv.org/abs/1311.2901).
- Robert Geirhos and others (2020), [Shortcut learning in deep neural networks](https://arxiv.org/abs/2004.07780).
- [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam): a package with many such methods.

Photos from [COCO](https://cocodataset.org/), all [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/): [desk](https://www.flickr.com/photos/mac-minimalist/4212612461/) by Michael Gorzka, [park](https://www.flickr.com/photos/24613361@N07/2516944023/) by Donelle, [street](https://www.flickr.com/photos/sgtransport/8195678412/) by SgTransport, [laptop](https://www.flickr.com/photos/78428166@N00/4845125160/) by Tony Alter, [pizza](https://www.flickr.com/photos/montage_man/3674288028/) by @joefoodie.

## Navigation

← Previous: [M12-06 Object detection and segmentation](../06-object-detection-segmentation/) · ↑ [M12 Computer Vision](../) · Next: [M13 Sequence models](../../13-sequence-models/) →
