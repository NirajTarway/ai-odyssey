# Variational autoencoders

*M14 Generative Models · Part 4: Deep Learning · Lesson 2 of 4*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/02-variational-autoencoders/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/02-variational-autoencoders/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/02-variational-autoencoders/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/02-variational-autoencoders/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • turn points on the map into clouds<br>• calculate the KL divergence, by hand and with a simulation<br>• let slopes flow through a random step<br>• invent pictures that nobody has ever taken<br>• order a kind: "a boot, please"<br>• judge inventions with two numbers and your eyes |
| **Before you start** | [M14-01 Autoencoders](../01-autoencoders/). [M01-19 KL divergence](../../../01-math/01-statistics/19-entropy-cross-entropy-kl/) helps |
| **Time** | about 50 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. The trainings take one to two minutes |
| **Data** | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT) |

## The picture

![Three lines of clothes. The first two lines, invented by the variational autoencoder, show soft but recognizable boots, shirts, trousers and shoes. The third line, from a plain autoencoder, shows ghosts.](images/clothes-nobody-designed.png)

*None of these garments exists. Lines 1 and 2 come from the VAE, line 3 from a plain autoencoder with random codes.*

## Why it matters

This is the first real generator of the course. The idea from 2013 is still at work: Stable Diffusion and many of its relatives use a variational autoencoder to go from pixels to codes, and back at the end.

## Intuition

A normal autoencoder gives every garment one exact address on the map. Ask for the house next door, and nobody has ever built one there: you get a ghost.

A VAE gives every garment a small **park** instead of an address. The decoder has walked through the whole park and knows it. A second rule says: all parks must lie close to the town centre. So they touch and overlap, and wherever you go, you're in somebody's park.

## Definitions

| Term | Meaning |
|---|---|
| cloud | a bell curve for every number of the code: a middle $m$ and a width $s$ |
| standard cloud (prior) | middle 0, width 1: where all clouds are pulled to |
| KL divergence | how far a cloud is from the standard cloud |
| reparameterization trick | $z = m + s \cdot \text{luck}$: the luck comes from outside, so slopes reach $m$ and $s$ |
| β | how strong the pull is |
| conditional VAE | is also told the kind, so you can order it |

## The formula

$$\text{loss} = \sum_{\text{pixels}} (x - \hat x)^2 + \beta \cdot \text{KL} \qquad\qquad \text{KL} = \frac{1}{2} \sum_{\text{numbers}} \left( m^2 + s^2 - 1 - \ln s^2 \right)$$

**By hand,** for one number of the code:

| Middle $m$ | Width $s$ | $m^2 + s^2 - 1 - \ln s^2$ | KL |
|---|---|---|---|
| 0 | 1 | 0 + 1 − 1 − 0 | **0** |
| 0 | 0.5 | 0 + 0.25 − 1 + 1.39 | **0.32** |
| 1 | 1 | 1 + 1 − 1 − 0 | **0.5** |
| 3 | 0.1 | 9 + 0.01 − 1 + 4.61 | **6.31** |

The network pays for being exact (a small width), and for being far away.

## The whole model

```mermaid
flowchart LR
    A["picture"] --> B["encoder"] --> C["middle m"] & D["width s"] --> E["z = m + s · luck"]
    L["luck"] --> E --> F["decoder"] --> G["rebuilt picture"]
    L2["to invent:<br>only luck"] -.-> F
```

## Results

**The tug-of-war:** what the strength of the pull changes (code with 16 numbers, 1,000 steps):

| β | Error of the copies | Variety of the inventions (real: 0.17) | Numbers in use | What you see |
|---|---|---|---|---|
| 0.01 | **0.017** | 0.01 | 16 | the best copies, but pale ghosts |
| 0.1 | 0.018 | 0.05 | 16 | |
| 1 | 0.024 | **0.10** | 5 | a good compromise |
| 10 | 0.041 | 0.07 | 2 | clean, but only simple shapes |

One number is never enough to judge: the pale ghosts have the smallest distance to real pictures of all!

## A look at the family

| | Autoencoder | VAE | GAN ([M14-03](../03-generative-adversarial-networks/)) | Diffusion ([M14-04](../04-diffusion-models/)) |
|---|---|---|---|---|
| invents pictures | no | yes | yes | yes |
| sharp | | no | yes | yes |
| training | easy | easy | difficult | easy, but long |
| speed when drawing | | one step | one step | many steps |
| gives a code for your picture | yes | yes | not directly | not directly |

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| **Two maps in 3D** | rotate, and switch between autoencoder and VAE (works without a kernel) |
| A round trip | ▶ fly in a circle through the map (works without a kernel) |
| The tug-of-war | from a weak to a strong pull (works without a kernel) |
| Inside one cloud | what does a garment look like all over its cloud? |
| The tailor | order a kind, mix two kinds, choose how daring |
| **Train a VAE live** | ▶ map, inventions, both parts of the loss and the backward pass |
| Quiz | seven questions |

## Exercises

1. A random place in the cloud.
2. The price of a cloud.
3. The whole loss.
4. On request.
5. The round way.
6. Challenge: better inventions without training.

<details>
<summary><b>Deep dive: where does this loss come from?</b></summary>

We'd like to maximize the chance $p(x)$ that our decoder produces the real pictures. For that, we'd have to try all codes $z$: $p(x) = \int p(x \mid z)\, p(z)\, dz$. That's impossible, because nearly every random code gives a picture that has nothing to do with $x$.

So the encoder proposes good codes: a cloud $q(z \mid x)$. With [Jensen's inequality](https://en.wikipedia.org/wiki/Jensen%27s_inequality), one gets a lower limit, the **ELBO** (evidence lower bound):

$$\ln p(x) \;\geq\; \underbrace{\mathbb{E}_{z \sim q} \left[ \ln p(x \mid z) \right]}_{\text{rebuild well}} - \underbrace{\text{KL}\left( q(z \mid x) \,\|\, p(z) \right)}_{\text{stay near the standard cloud}}$$

Push up the limit, and the chance goes up, too. If the pixels are bell curves around the drawing with the spread $\sigma$, then $-\ln p(x \mid z)$ is the squared error divided by $2\sigma^2$, plus a constant. So β in our loss is $2\sigma^2$: how much inaccuracy we expect. β = 1 means $\sigma \approx 0.71$.

"Variational" is the old name for this method: replace an integral that nobody can solve with the search for the best simple distribution.

</details>

## Summary

- A VAE gives every picture a cloud: a middle and a width.
- The KL pulls all clouds towards the standard bell curve. That closes the holes.
- The reparameterization trick lets slopes flow through a random step.
- To invent: draw random numbers, decode.
- β decides between good copies and good inventions.
- With the kind as an extra input, you can order what you want.
- The squared error makes the pictures blurry.

## Further reading

- Diederik Kingma and Max Welling (2013), [Auto-encoding variational Bayes](https://arxiv.org/abs/1312.6114): the original paper.
- Diederik Kingma and Max Welling (2019), [An introduction to variational autoencoders](https://arxiv.org/abs/1906.02691): the friendly long version.
- Irina Higgins and others (2017), [β-VAE](https://openreview.net/forum?id=Sy2fzU9gl): turning the pull into a knob.
- Robin Rombach and others (2021), [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752): the paper behind Stable Diffusion.

## Navigation

← Previous: [M14-01 Autoencoders](../01-autoencoders/) · ↑ [M14 Generative models](../) · Next: [M14-03 Generative adversarial networks](../03-generative-adversarial-networks/) →
