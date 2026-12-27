# Vision transformers

*M13 Sequences and Transformers · Part 4: Deep Learning · Lesson 7 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/07-vision-transformers/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/07-vision-transformers/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/07-vision-transformers/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/13-sequence-models/07-vision-transformers/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • turn a picture into a sentence of patches<br>• build a vision transformer (ViT) in about 40 lines<br>• explain what a ViT knows about space (nothing!), and why it needs so many examples<br>• load a large ViT that was trained without labels, and look through its eyes<br>• classify photos with only a few labelled examples |
| **Before you start** | [M13-05 The Transformer architecture](../05-transformer-architecture/) and [M12-02 Convolutions](../../12-cnn-vision/02-convolutions/) |
| **Time** | about 50 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. The trainings take one to two minutes. Downloads: about 150 MB |
| **Data and model** | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT), [bean leaves](https://github.com/AI-Lab-Makerere/ibean) (MIT), [DINO](https://github.com/facebookresearch/dino) (Meta AI, Apache 2.0) |

## The picture

![A photo of two cats on a desk and seven maps of attention. In the maps, the two cats are bright, and the table, the screen and the wall are dark.](images/two-cats-without-a-word.png)

*Nobody ever told this network what a cat is. It found out by itself what belongs together.*

## Why it matters

In 2020, researchers cut photos into small squares and gave them to a transformer, as if the squares were words. It worked. Since then, one architecture reads texts, photos, sound and videos. That's why a chatbot can look at your photo.

## Intuition

Imagine a jigsaw puzzle in a box, every piece with a number on its back. You never see the finished picture. But each piece may ask all the others: "Who of you has fur, too?" After a few rounds, the pieces with fur have found each other, and a speaker for all of them says: "We're a cat."

A CNN begins with the finished picture and a magnifying glass: it knows from the start that neighbours belong together. A ViT must learn even that.

## Definitions

| Term | Meaning |
|---|---|
| patch | a small square of the picture, usually 16 × 16 pixels: one "word" |
| patch embedding | the matrix that turns the pixels of a patch into a vector |
| summary token (class token) | an extra vector that collects from all patches and gives the answer |
| ViT | vision transformer: an encoder that reads patches |
| inductive bias | what's built into a model before it sees any data, such as "neighbours belong together" |
| self-supervised | learning without labels: the task is made from the data itself |
| foundation model | trained once at great cost, used for many tasks |
| multimodal | working with several kinds of data, such as pictures and text |

## The formula

$$\text{tokens} = \frac{\text{height}}{p} \cdot \frac{\text{width}}{p} + 1 \qquad\qquad \text{weights per head} = \text{tokens}^2$$

**By hand,** for a photo with 224 × 224 pixels:

| Patch size $p$ | Patches | Tokens | Weights in one attention table |
|---|---|---|---|
| 32 | 7 · 7 = 49 | 50 | 2,500 |
| 16 | 14 · 14 = 196 | 197 | 38,809 |
| 8 | 28 · 28 = 784 | 785 | 616,225 |
| 1 (every pixel) | 224 · 224 = 50,176 | 50,177 | 2.5 billion |

Half the patch size: four times as many words, 16 times as large a table.

## The whole model

```mermaid
flowchart LR
    A["photo"] --> B["cut into<br>patches"] --> C["one vector<br>per patch"] --> D["+ summary token<br>+ addresses"] --> E["blocks:<br>attention without mask,<br>feed-forward"] --> F["summary token"] --> G["answer"]
```

## Results

**What's built in, and what must be learned?** Clothes of Fashion-MNIST, average of three runs, 1,500 steps:

| Pictures for the training | CNN | ViT | Distance |
|---|---|---|---|
| 300 | 77% | 65% | 12 points |
| 3,000 | 87% | 81% | 7 points |
| 15,000 | 91% | 86% | 5 points |
| 60,000 | 92% | 87% | 5 points |
| 60,000, all cut and scrambled in the same way | 91% | 87% | |

![Line chart: with 300 pictures, the CNN reaches 77% and the ViT 65%. With 60,000 pictures, the CNN reaches 92% and the ViT 87%.](images/more-examples-needed.png)

Scrambled pictures? The ViT doesn't even notice. In the paper of 2020, ViTs lost against CNNs with 1.3 million photos, were about equal with 14 million, and won with 300 million.

**Learned without a single label:** where does DINO look?

![A photo of two cats on a desk and seven maps of attention. In the maps, the two cats are bright, and the table, the screen and the wall are dark.](images/two-cats-without-a-word.png)

**Sick bean leaves,** right on 128 new photos, with DINO's description and a logistic regression:

| Labelled photos per kind | DINO + logistic regression |
|---|---|
| 5 | 75% |
| 10 | 83% |
| 20 | 87% |
| 44 (all) | 90% |

With all 133 photos, the frozen ResNet of [M12-05](../../12-cnn-vision/05-transfer-learning-pretrained-models/) got 81%.

## CNN or ViT?

| Your situation | Take |
|---|---|
| a few hundred photos | a trained model (ViT or CNN) as a describer, and a simple classifier |
| some thousand photos | a trained model, fine-tuned |
| you must train from zero | a CNN, unless you have millions of photos |
| a phone or a small chip | a small CNN, or a model that mixes both |
| pictures and text together | a ViT: it fits to a language model |

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| Read a photo word by word | ▶ press play and follow the patches (works without a kernel) |
| **Where does it look?** | through 12 blocks and 6 heads of a large ViT (works without a kernel) |
| A cloud of patches | rotate 3,900 patches in 3D (works without a kernel) |
| The addresses it learned | rotate the map of neighbours (works without a kernel) |
| Ask a patch | what's similar, and where does it look? |
| **Train a ViT live** | ▶ press play: attention, test, addresses and backward pass, also with scrambled pictures |
| Quiz | seven questions |

## Exercises

1. How long is the sentence?
2. Cut a picture into words.
3. Put it together again.
4. Cut out what's important.
5. A larger photo: stretch the addresses.
6. Challenge: find the object, without any training.

<details>
<summary><b>Deep dive: how can one learn without labels?</b></summary>

DINO means "self-**di**stillation with **no** labels". There are two networks with the same structure, a student and a teacher. Both get different crops of the same photo, and both give a list of scores, which a softmax turns into chances $p$.

The student learns to say what the teacher says:

$$\text{loss} = -\sum_k p^{\text{teacher}}_k \ln p^{\text{student}}_k$$

And the teacher? It isn't trained. It's a slow average of the earlier students: $\text{teacher} \leftarrow 0.996 \cdot \text{teacher} + 0.004 \cdot \text{student}$.

There's an easy way to cheat: always give the same answer for all photos. Then the loss is perfect, and nothing is learned. Two tricks prevent it. **Centering** subtracts the average answer from the teacher's scores, so that no answer can win everywhere. **Sharpening** (a low temperature) makes the teacher decide, so that it can't answer "everything equally".

The teacher sees large crops, the student also gets small ones. So the student must conclude from an ear to the whole cat. To manage that, it must know what belongs together. That's where the maps above come from.

</details>

## Summary

- A ViT cuts a picture into patches and reads them like words.
- It's an encoder: no mask, and a summary token that gives the answer.
- Nothing about space is built in. It learns the neighbours, so it needs many examples.
- With little data CNNs win, with very much data ViTs do.
- Trained without labels, a ViT finds out by itself where the objects are.
- With such a describer, a few labelled photos are enough.

## Further reading

- Alexey Dosovitskiy and others (2020), [An image is worth 16x16 words](https://arxiv.org/abs/2010.11929): the ViT paper.
- Mathilde Caron and others (2021), [Emerging properties in self-supervised vision transformers](https://arxiv.org/abs/2104.14294): DINO.
- Alec Radford and others (2021), [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020): CLIP, pictures and words together.
- Hugo Touvron and others (2020), [Training data-efficient image transformers](https://arxiv.org/abs/2012.12877): how to need fewer photos.

Photos from [COCO](https://cocodataset.org/), all [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/): [desk](https://www.flickr.com/photos/mac-minimalist/4212612461/) by Michael Gorzka, [park](https://www.flickr.com/photos/24613361@N07/2516944023/) by Donelle, [street](https://www.flickr.com/photos/sgtransport/8195678412/) by SgTransport, [laptop](https://www.flickr.com/photos/78428166@N00/4845125160/) by Tony Alter, [pizza](https://www.flickr.com/photos/montage_man/3674288028/) by @joefoodie.

## Navigation

← Previous: [M13-06 Building a tiny transformer](../06-tiny-transformer-pytorch/) · ↑ [M13 Sequences and Transformers](../) · Next: [M14 Generative models](../../14-generative/) →
