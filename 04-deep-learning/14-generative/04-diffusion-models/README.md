# Diffusion models

*M14 Generative Models · Part 4: Deep Learning · Lesson 4 of 4*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/04-diffusion-models/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/04-diffusion-models/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/04-diffusion-models/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/04-diffusion-models/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • destroy data with noise, and calculate one step by hand<br>• train a network that says which noise is in an example<br>• walk back from pure noise to something new<br>• see what early and late steps do<br>• count how many steps you need<br>• order invented clothes with "guidance" |
| **Before you start** | [M14-03 Generative adversarial networks](../03-generative-adversarial-networks/) and [M12-06 Object detection and segmentation](../../12-cnn-vision/06-object-detection-segmentation/) |
| **Time** | about 50 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. All cells of the lesson take one to two minutes |
| **Data** | points on a map, and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT) |

## The picture

![Six lines with ten kinds of clothes. The first line shows only noise. Line by line, shadows appear, then shapes, and the last line shows clean pictures of a T-shirt, trousers, a pullover, a dress, a coat, a sandal, a shirt, a sneaker, a bag and an ankle boot.](images/clothes-out-of-the-noise.png)

*From pure noise to clothes that nobody has designed. The network only guesses the noise, again and again.*

## Why it matters

Many programs that make pictures, videos or music from a few words rest on one simple idea. Destroy a picture step by step with noise, and let a network learn to undo it. Then start with *only* noise, and something new comes out. There's no duel between two networks, so the training runs calmly.

## Intuition

A drop of ink spreads in a glass of water until everything is grey. Nobody can undo that in one go. But for a *tiny* moment, you could say: "this bit of ink was a little further to the left just before". Say that again and again, and you walk back to the drop.

With data, it's the same. Mixing in noise is easy. The network only learns to look at something noisy and say which noise is in it.

## Definitions

| Term | Meaning |
|---|---|
| noise | random numbers from a bell curve |
| time $t$ | how spoiled an example is: 0 is clean, 1 is only noise |
| forward process | mixing noise into real data. Nothing is learned here |
| reverse process | the walk back: from noise to an example, in several steps |
| U-Net | a network that goes down to a small picture and up again, with shortcuts |
| guidance | a knob that makes the order count more |
| latent diffusion | diffusion on the small codes of an autoencoder, not on the pixels |

## The formula

$x_0$ is a clean example, $\varepsilon$ is noise, and $\hat\varepsilon$ is the network's guess of it.

$$x_t = \cos \left( \tfrac{\pi}{2} t \right) \cdot x_0 + \sin \left( \tfrac{\pi}{2} t \right) \cdot \varepsilon \qquad\qquad \text{loss} = \left( \hat\varepsilon(x_t, t) - \varepsilon \right)^2$$

The cosine says how much is **kept**, the sine how much **dirt** comes in. Their squares add up to 1. The loss is the mean squared error.

**By hand,** for one number, 2.00, with the noise −0.60 at the time ⅓:

| Step | Calculation | Result |
|---|---|---|
| destroy | 0.866 · 2.00 + 0.500 · (−0.60) | **1.432** |

**One step back,** to the time 0.2. The network guesses the noise −0.5:

| Step | What happens | Result |
|---|---|---|
| 1. rough idea | take *all* the guessed noise out | 1.942 |
| 2. less noise | put a little less of it back in | **1.693** |

## The whole model

```mermaid
flowchart LR
    subgraph training
        X["real example"] --> M["mix at a random time"]
        E["noise"] --> M
        M --> N["network"] --> L["guessed noise<br>against true noise"]
    end
    subgraph inventing
        S["pure noise"] --> G["guess the noise"] --> C["take it out,<br>put a little less back"]
        C -. "repeat" .-> G
        C --> O["new example"]
    end
```

The network also gets the time. For pictures, it gets the kind of garment too.

## Results

**A map with eight islands.** A network with 34,690 weights trains for 3,000 steps, about 10 seconds on a laptop. Its loss on new points is 0.389. The best possible guess, which knows the map (Bayes' rule), has 0.379. So a loss far from zero is no failure.

**Training makes the points land.** Each walk has 50 steps. After 100 training steps, the points find 1 island. After 500, they find all 8, and then they only get more exact:

| Training steps | 0 | 100 | 500 | 1,000 | 3,000 |
|---|---|---|---|---|---|
| share of points on land | 0% | 14% | 47% | 85% | **95%** |

The [GAN of M14-03](../03-generative-adversarial-networks/) had 83%.

**How many walking steps?**

| Walking steps | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 200 |
|---|---|---|---|---|---|---|---|---|
| islands found | 2 | 5 | 8 | 8 | 8 | 8 | 8 | 8 |
| share on land | 12% | 32% | 57% | 82% | 91% | 96% | 97% | 97% |

**Invented clothes.** A U-Net with 578,753 weights was trained for this course: 30,000 steps, 17 minutes on a graphics card. 10 pictures in 25 steps take under a second on a laptop. Sharpness means how strongly neighbouring pixels differ:

| Pictures | Sharpness |
|---|---|
| real | 0.156 |
| diffusion | **0.149** |
| GAN of [M14-03](../03-generative-adversarial-networks/) | 0.150 |
| VAE of [M14-02](../02-variational-autoencoders/) | 0.086 |

**Guidance**, on 100 pictures. The network guesses once with the order and once without, and the difference is stretched. "Order understood" asks the five most similar real pictures. This test gets only 86% of *real* pictures right.

| Guidance | Order understood | Variety within a kind | Sharpness |
|---|---|---|---|
| 0 | 16% | 0.228 | 0.152 |
| 1 | 79% | 0.154 | 0.142 |
| 3 | **95%** | 0.131 | 0.145 |
| 8 | 96% | 0.139 | 0.168 |

## When to use it, and when not

| Your situation | Take |
|---|---|
| your own small data of one narrow kind, and many steps are fine | a small diffusion model of your own |
| pictures of one narrow kind, drawn in one fast step | a [GAN](../03-generative-adversarial-networks/) |
| pictures from sentences | a pretrained model. Don't train your own |
| change or repair a photo | spoil a part of it, and walk back |
| evidence or medical pictures | **never** let it invent what's missing |
| put a real person into a scene that they haven't agreed to | **never** |

Label what's generated. Large models can also repeat pictures from their training, so check for copies.

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| **Destroy and rebuild** | ▶ compare the two clouds (works without a kernel) |
| Journeys through the time in 3D | rotate it, and follow single points (works without a kernel) |
| Clothes out of the fog | see what the network already believes (works without a kernel) |
| The tailor | order, guidance, number of steps |
| Change a picture | spoil it partly, and order something else |
| **Train a diffusion model live** | ▶ points, arrows, test and backward pass |
| Quiz | seven questions |

## Exercises

1. Destroy a picture.
2. Undo it.
3. The loss of the training.
4. One step back.
5. Guidance.
6. Challenge: fill a hole.

For the challenge, on 40 pictures, the solution's error in the hole is 0.047. Filling in the average garment gives 0.086, and leaving it empty 0.357.

<details>
<summary><b>Deep dive: why does guessing the noise work?</b></summary>

**The best guess is an average.** Many pairs of clean example and noise can lead to the same noisy point $x$. The network can only give one answer. The squared error is smallest if that answer is the average over all of them:

$$\hat\varepsilon^*(x, t) = \mathbb{E} \left[ \varepsilon \mid x_t = x \right]$$

This is called the posterior mean.

**The average points to where the data is.** Let $p_t(x)$ be the density of the noisy data at the time $t$. The slope of its logarithm, $\nabla \log p_t(x)$, is called the *score*. It points towards where the data is denser. For our mixing formula, one can show:

$$\hat\varepsilon^*(x, t) = -\sin \left( \tfrac{\pi}{2} t \right) \cdot \nabla \log p_t(x)$$

So the guessed noise points *away* from the data. Take it out, and you move towards it.

**It's a bound, too.** Like the [VAE](../02-variational-autoencoders/), a diffusion model can be trained with a lower bound on how likely the data is. For diffusion, this bound splits into one term per time, and each term is a squared error on the noise with its own weight. The simple loss above drops these weights. So it's a reweighted version of the bound.

</details>

## Summary

- Destroying data with noise is easy, and you can jump to any time at once.
- A network learns one thing: which noise is in it? The loss is a squared error.
- To invent, start with pure noise. Guess the noise, take it out, put a little less back, and repeat.
- Early steps decide the big picture, late steps the details.
- It needs many runs of the network for one picture, but the training is calm.
- Guidance trades variety for obedience.

## Further reading

- Jonathan Ho, Ajay Jain and Pieter Abbeel (2020), [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239): the paper that made diffusion popular.
- Jiaming Song, Chenlin Meng and Stefano Ermon (2020), [Denoising diffusion implicit models](https://arxiv.org/abs/2010.02502): the walk with fewer steps (DDIM).
- Jonathan Ho and Tim Salimans (2022), [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598): the guidance trick.
- Robin Rombach and others (2021), [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752): the idea behind Stable Diffusion.
- Andreas Lugmayr and others (2022), [RePaint](https://arxiv.org/abs/2201.09865): fill holes in pictures.

## Navigation

← Previous: [M14-03 Generative adversarial networks](../03-generative-adversarial-networks/) · ↑ [M14 Generative models](../) · Next: [Part 4 capstone](../../capstone/) →
