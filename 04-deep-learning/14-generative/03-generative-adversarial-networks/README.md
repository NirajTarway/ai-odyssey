# Generative adversarial networks

*M14 Generative Models · Part 4: Deep Learning · Lesson 3 of 4*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/03-generative-adversarial-networks/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/03-generative-adversarial-networks/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/03-generative-adversarial-networks/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/14-generative/03-generative-adversarial-networks/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • let a forger and a judge train against each other<br>• calculate one round by hand<br>• see what the judge tells the forger, as arrows<br>• break the duel, and spot mode collapse<br>• measure quality and variety, because the loss doesn't tell you<br>• order invented clothes, sharp ones this time |
| **Before you start** | [M14-02 Variational autoencoders](../02-variational-autoencoders/) and [M11-04 Activation and loss functions](../../11-nn-foundations/04-activation-functions-loss-functions/) |
| **Time** | about 50 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop. All trainings in the lesson take about a minute |
| **Data** | points on a map, and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT) |

## The picture

![Five lines with ten kinds of clothes. The first line is real, the other four are invented by the forger: T-shirts, trousers, pullovers, dresses, coats, sandals, shirts, sneakers, bags and ankle boots with sharp edges, seams and soles.](images/sharp-clothes-from-a-duel.png)

*Only the first line is real. The forger has never seen a real picture, only the judge's advice.*

## Why it matters

The variational autoencoder invents pictures, but they're blurry. In 2014, Ian Goodfellow had another idea: let two networks play against each other. For years, GANs made the sharpest invented pictures, and the first faces of people who don't exist. Today, diffusion models do most of this work. But the judge lives on: in programs that enlarge photos, and in very fast picture generators.

## Intuition

A forger wants to paint banknotes. A judge wants to spot the forged ones. At first, both are beginners. The judge finds a mistake: "the edge is wrong". The forger learns to paint the edge. So the judge must look more closely. And so on, until nobody can tell the difference.

The forger never sees a real note. It learns only from what the judge tells it.

## Definitions

| Term | Meaning |
|---|---|
| generator | the forger: random numbers go in, an example comes out |
| discriminator | the judge: an example goes in, a score comes out. High means "I think it's real" |
| adversarial | the two want opposite things |
| GAN | generative adversarial network: a generator and a discriminator that train against each other |
| mode collapse | the forger makes the same few things again and again |
| deepfake | a generated picture or video that shows real people in things that never happened |

## The formula

$D(x)$ is the judge's chance that $x$ is real. $G(z)$ is what the forger makes from the random numbers $z$.

$$\text{loss of the judge} = -\ln D(x) - \ln \left( 1 - D(G(z)) \right) \qquad\qquad \text{loss of the forger} = -\ln D(G(z))$$

**By hand,** for one round. The judge gives a real note 80%, and a forged one 30%:

| Player | Calculation | Loss |
|---|---|---|
| judge | 0.22 + 0.36 | **0.58** |
| forger | −ln 0.3 | **1.20** |

The judge's loss is small if the real note gets close to 1 and the forged one close to 0. The forger's loss is small if the judge believes the forged note.

## The whole model

```mermaid
flowchart LR
    Z["random numbers"] --> G["forger<br>(generator)"] --> F["forged example"] --> D["judge<br>(discriminator)"]
    R["real examples"] --> D
    D --> S["score: real or forged?"]
    S -. "the judge learns to tell them apart" .-> D
    S -. "slopes run through the judge:<br>the forger learns to be believed" .-> G
```

The two take turns. While the judge learns, the forger must not change (`detach`). While the forger learns, only the forger makes a step.

## Results

**The duel on a map with eight islands.** The real points lie on the islands. With equal learning rates of 0.001, after 3,000 rounds: **all 8 islands**, with 83% of the forged points on land.

**How to break it.** Three trials each, after 1,500 rounds:

| Setting | Islands found | Share of points on land |
|---|---|---|
| equally fast | 8, 8, 8 | 67 to 74% |
| forger 5 times as fast | 2, 1, 2 | 18 to 45% |
| judge 10 times as slow | 0 | the points land nowhere |

**The judge's advice** gets weaker where the forger is already good. After 3,000 rounds, the median length of the arrows is 0.3 for points on land and 3.6 for points at sea.

**The loss doesn't tell who's winning.** After a wild start, both curves hardly move for thousands of rounds, while the points still get better. So look at what the forger makes.

**Invented clothes.** A forger with 701,697 weights was trained for this course: 24,000 rounds, 10 minutes on a graphics card. It uses a hinge loss, spectral normalization, falling learning rates and averaged weights. Sharpness means how strongly neighbouring pixels differ:

| Pictures | Sharpness |
|---|---|
| real | 0.156 |
| GAN | **0.150** |
| VAE of [M14-02](../02-variational-autoencoders/) | 0.086 |

## When to use it, and when not

| Your situation | Take |
|---|---|
| sharp pictures of one narrow kind, drawn in one step | a GAN |
| make a photo larger, with sharp details | a model that was trained with a judge |
| an easy and steady training, blurry is fine | a [VAE](../02-variational-autoencoders/) |
| pictures of almost anything, from a sentence | a pretrained [diffusion model](../04-diffusion-models/) |
| put a real person into a scene that they haven't agreed to | **never** |

Label what's generated. In more and more countries, that's the law. Don't rely on programs that promise to detect fakes: a good judge is exactly what a forger trains with.

## Notebooks in this lesson

| Playground section | What you do |
|---|---|
| **A fair duel and an unfair one** | ▶ watch both side by side (works without a kernel) |
| The judge's landscape in 3D | rotate it, and see it grow (works without a kernel) |
| How the forger learned to draw | from the first round to the last (works without a kernel) |
| You are the judge | real or invented? |
| The tailor | order, mix two kinds, choose how daring |
| **Train a GAN live** | ▶ points, the judge's opinion, arrows, test and backward pass |
| Quiz | seven questions |

## Exercises

1. The judge's loss.
2. Quality and variety.
3. The perfect judge.
4. One round of the duel.
5. Find the copycat.
6. Challenge: order an island.

For the challenge, the solution puts 100% of the points on the ordered island.

<details>
<summary><b>Deep dive: what is the duel really minimizing?</b></summary>

Put both games into one number, the value:

$$V = \mathbb{E}_{x \sim p_{\text{real}}} \left[ \ln D(x) \right] + \mathbb{E}_{x \sim p_{\text{forged}}} \left[ \ln (1 - D(x)) \right]$$

The judge wants $V$ large: its loss is $-V$. In the original game, the forger wants $V$ small.

**The perfect judge.** Look at one place $x$. There, the judge should make $p_{\text{real}} \ln D + p_{\text{forged}} \ln (1 - D)$ as large as possible. Set the slope to zero, and you get

$$D^*(x) = \frac{p_{\text{real}}(x)}{p_{\text{real}}(x) + p_{\text{forged}}(x)}$$

**Put it back in.** With this judge, the value is

$$V(D^*) = -\ln 4 + 2 \cdot \text{JSD} \left( p_{\text{real}} \,\|\, p_{\text{forged}} \right)$$

JSD is the Jensen-Shannon divergence. It measures how different two distributions are. It's never negative, and it's 0 only if both are the same. So against a perfect judge, the forger can only push the value down by coming closer to the real data. The lowest possible value is $-\ln 4$. Then the judge says ½ everywhere, and its loss is $2 \ln 2 = 1.39$.

**Be careful.** The forger in this lesson doesn't minimize $V$. It minimizes $-\ln D(G(z))$, the *non-saturating* loss, because it gives stronger slopes when the judge is sure that a point is forged. For this loss, the story above is only the intuition. The judge is also never perfect in a real training.

</details>

## Summary

- A generator and a discriminator train against each other.
- The judge learns to tell real from forged, and its slopes teach the forger.
- The loss is learned, so the pictures are sharp, not averaged.
- If one player is too fast or too slow, the duel breaks. A forger with too little variety: mode collapse.
- The loss doesn't show the progress. Look at the results, and check quality and variety.
- Realistic inventions can hurt people. Label them, and never fake real people.

## Further reading

- Ian Goodfellow and others (2014), [Generative adversarial networks](https://arxiv.org/abs/1406.2661): the original paper.
- Alec Radford, Luke Metz and Soumith Chintala (2015), [Unsupervised representation learning with deep convolutional GANs](https://arxiv.org/abs/1511.06434): GANs with CNNs (DCGAN).
- Takeru Miyato and others (2018), [Spectral normalization for generative adversarial networks](https://arxiv.org/abs/1802.05957): how to keep the judge calm.
- Tero Karras, Samuli Laine and Timo Aila (2018), [A style-based generator architecture for GANs](https://arxiv.org/abs/1812.04948): the faces of StyleGAN.

## Navigation

← Previous: [M14-02 Variational autoencoders](../02-variational-autoencoders/) · ↑ [M14 Generative models](../) · Next: [M14-04 Diffusion models](../04-diffusion-models/) →
