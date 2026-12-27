# Autoencoders

*M14 Generative Models · Part 4: Deep Learning · Lesson 1 of 4*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/01-autoencoders/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/01-autoencoders/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/01-autoencoders/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/01-autoencoders/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • squeeze a picture into a few numbers and rebuild it<br>• choose the width of the bottleneck, and compare with PCA<br>• read a latent space and walk through it<br>• clean noisy pictures<br>• find things that don't belong |
| **Before you start** | [M11-06 The training loop](../../11-nn-foundations/06-training-loop-optimizers/) and [M09-04 PCA](../../../03-machine-learning/09-unsupervised/04-pca-t-sne-umap/) |
| **Time** | about 45 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. The trainings take one to two minutes |
| **Data** | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT) |

## The picture

![Left: 10,000 garments as points on a map with 2 numbers, coloured by kind; trousers, bags and shoes have their own regions. Right: what the decoder draws at each place, from pullovers over dresses to trousers, and from boots to sneakers.](images/a-map-nobody-drew.png)

*Nobody told the network that there are ten kinds of clothes. The map comes from the pictures alone.*

## Why it matters

Picture generators don't paint pixels. They work with short descriptions, and a decoder turns these into pictures. The autoencoder is where this idea begins. It also cleans pictures, finds faulty products, and needs no labels for any of it.

## Intuition

Describe a shoe on the phone, so that your friend can draw it. You won't read out 784 grey values. You say: "ankle boot, dark, flat heel". Your friend knows shoes and fills in the rest.

The shorter your call must be, the more you both have to know about shoes. That's why the bottleneck teaches the network something.

## Definitions

| Term | Meaning |
|---|---|
| encoder | turns the picture into a few numbers |
| code | these few numbers |
| bottleneck | the narrow middle that everything must go through |
| decoder | rebuilds the picture from the code |
| latent space | the space of all codes: a hidden map on which similar things lie close together |
| denoising autoencoder | gets a noisy input and must return the clean one |

## The formula

$$z = \text{encoder}(x) \qquad \hat x = \text{decoder}(z) \qquad \text{loss} = \frac{1}{n} \sum_{i=1}^{n} (x_i - \hat x_i)^2$$

**By hand,** for a "picture" with four pixels:

| | Pixel 1 | Pixel 2 | Pixel 3 | Pixel 4 | |
|---|---|---|---|---|---|
| original $x$ | 1.0 | 0.8 | 0.0 | 0.2 | |
| rebuilt $\hat x$ | 0.9 | 0.8 | 0.2 | 0.1 | |
| squared difference | 0.01 | 0 | 0.04 | 0.01 | average: **0.015** |

## The whole model

```mermaid
flowchart LR
    A["picture<br>784 pixels"] --> B["encoder<br>784 → 256 → 128"] --> C["code<br>16 numbers"] --> D["decoder<br>128 → 256 → 784"] --> E["rebuilt picture"]
    E -. "compare with the picture itself" .-> A
```

## Results

**How narrow may it be?** Error on 10,000 new pictures (always the average picture: 0.087):

| Numbers per picture | PCA | Autoencoder |
|---|---|---|
| 2 | 0.046 | **0.027** |
| 32 | **0.015** | 0.016 |
| 64 | **0.010** | 0.015 |

With few numbers, the autoencoder wins clearly. With many, plain PCA is better. A longer training would help the network, but it's an honest warning.

**Two other uses of the same network:**

| Task | How | Result |
|---|---|---|
| clean noisy pictures | train noisy → clean | error 0.160 → 0.018 (best blur: 0.026) |
| guard a sneaker factory | train with sneakers only, ring for large errors | AUC 0.98; but about half of the ankle boots slip through |

## When to use it, and when not

| Your situation | Take |
|---|---|
| squeeze data a little, quickly | PCA |
| very short codes for pictures, a map | an autoencoder |
| only good examples, and you look for bad ones | an autoencoder, or an isolation forest ([M09-05](../../../03-machine-learning/09-unsupervised/05-anomaly-detection/)) for tables |
| make files smaller | JPEG, PNG or ZIP: they work for everything |
| invent new pictures | not this one: its map has holes. Take the [next lesson](../02-variational-autoencoders/) |

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| **The hidden map in 3D** | rotate 3,000 clothes, filter by kind (works without a kernel) |
| A walk through the map | ▶ one garment turns into the next (works without a kernel) |
| Through the bottleneck | from 2 to 64 numbers, against PCA (works without a kernel) |
| Point at the map | the decoder draws what's there |
| Clean a picture | grains, dots, holes, stripes: what can it repair? |
| **Train an autoencoder live** | ▶ pictures, map, loss, test and backward pass while it learns |
| Quiz | seven questions |

## Exercises

1. One error per picture.
2. The alarm.
3. Build the hourglass.
4. The walk.
5. One step of learning to clean.
6. Challenge: fill the hole.

<details>
<summary><b>Deep dive: PCA is an autoencoder, too</b></summary>

Take an autoencoder without ReLU and sigmoid: one matrix squeezes, one matrix rebuilds. Train it with the squared error. The best solution spans exactly the same space as the first principal components (Baldi and Hornik, 1989).

So PCA is the best *linear* autoencoder, and it's found in one step, without training. Everything that an autoencoder can do better comes from the bends, the ReLUs between the layers. With very few numbers, bends help a lot: the clothes don't lie on a flat plane. With many numbers, a flat space is already good enough, and then it counts that PCA finds the perfect solution, while the network only comes close.

</details>

## Summary

- An autoencoder squeezes data into a short code and rebuilds it. The data is its own goal: no labels.
- The bottleneck forces it to learn what's typical.
- With very few numbers, it's much better than PCA. With many, it often isn't.
- Similar things get similar codes: a map called latent space.
- With noisy inputs it learns to clean, with only good examples to raise the alarm.
- Its map has holes, so random codes don't give good pictures.

## Further reading

- Geoffrey Hinton and Ruslan Salakhutdinov (2006), [Reducing the dimensionality of data with neural networks](https://www.science.org/doi/10.1126/science.1127647): deep autoencoders against PCA.
- Pascal Vincent and others (2010), [Stacked denoising autoencoders](https://www.jmlr.org/papers/v11/vincent10a.html): learning by cleaning.
- Ian Goodfellow, Yoshua Bengio and Aaron Courville (2016), [Deep Learning, chapter 14](https://www.deeplearningbook.org/contents/autoencoders.html).

## Navigation

← Previous: [M13-07 Vision transformers](../../13-sequence-models/07-vision-transformers/) · ↑ [M14 Generative models](../) · Next: [M14-02 Variational autoencoders](../02-variational-autoencoders/) →
